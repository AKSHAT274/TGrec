import torch as t
import Utils.TimeLogger as logger
from Utils.TimeLogger import log
from Params import args
from Model import TGrec
from DataHandler import DataHandler
import numpy as np
import pickle
from Utils.Utils import *
import os
import setproctitle
import gc

class Coach:
    def __init__(self, handler):
        self.handler = handler

        print("USER", args.user, "ITEM", args.item)
        print("NUM OF INTERACTIONS", self.handler.trnLoader.dataset.__len__())
        self.metrics = dict()
        mets = ["Loss", "preLoss", "Recall", "NDCG"]
        for met in mets:
            self.metrics["Train" + met] = list()
            self.metrics["Test" + met] = list()

    def makePrint(self, name, ep, reses, save):
        ret = "Epoch %d/%d, %s: " % (ep, args.epoch, name)
        for metric in reses:
            val = reses[metric]
            ret += "%s = %.4f, " % (metric, val)
            tem = name + metric
            if save and tem in self.metrics:
                self.metrics[tem].append(val)
        ret = ret[:-2] + "  "
        return ret

    def run(self):
        self.prepareModel()
        log("Model Prepared")
        if args.load_model != None:
            self.loadModel()
            stloc = len(self.metrics["TrainLoss"]) * args.tstEpoch - (args.tstEpoch - 1)
        else:
            stloc = 0
            log("Model Initialized")
        for ep in range(stloc, args.epoch):
            reses = self.trainEpoch()
            log(self.makePrint("Train", ep, reses, True))
            self.saveHistory()
            print()
        reses = self.testEpoch()
        log(self.makePrint("Test", args.epoch, reses, True))
        self.saveHistory()

    def testOnly(self):
        self.prepareModel()
        log("Model Prepared")
        if args.load_model is None:
            log("ERROR: load_model must be specified for test-only mode")
            return
        self.loadModel()
        log("Model Loaded for Testing")

        reses = self.testEpoch()
        log(self.makePrint("Test", 0, reses, False))

    def prepareModel(self):
        self.model = TGrec().cuda()
        self.opt = t.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)

    def trainEpoch(self):
        trnLoader = self.handler.trnLoader
        trnLoader.dataset.negSampling()
        epLoss, epPreLoss = 0, 0
        steps = trnLoader.dataset.__len__() // args.batch
        for i, tem in enumerate(trnLoader):
            ancs, poss, negs = tem
            ancs = ancs.long().cuda()
            poss = poss.long().cuda()
            negs = negs.long().cuda()

            bprLoss = self.model.calcLosses(ancs, poss, negs, self.handler.torchBiAdj)
            loss = bprLoss

            epLoss += loss.item()
            epPreLoss += bprLoss.item()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            log(
                "Step %d/%d: loss = %.3f         " % (i, steps, loss),
                save=False,
                oneline=True,
            )
        ret = dict()
        ret["Loss"] = epLoss / steps
        ret["preLoss"] = epPreLoss / steps
        return ret

    def testEpoch(self):
        tstLoader = self.handler.tstLoader
        epLoss, epRecall, epNdcg = [0] * 3
        i = 0
        num = tstLoader.dataset.__len__()
        steps = num // args.tstBat

        with t.no_grad():
            for usr, trnMask in tstLoader:
                i += 1
                usr = usr.long().cuda()
                trnMask = trnMask.cuda()
                usrEmbeds, itmEmbeds = self.model.predict(self.handler.torchBiAdj)
                chunk_size = 100000
                num_items = itmEmbeds.shape[0]
                num_chunks = (num_items + chunk_size - 1) // chunk_size

                topk_per_chunk = min(
                    args.topk * 3, chunk_size
                )
                all_topk_scores = []
                all_topk_indices = []

                for chunk_idx in range(num_chunks):
                    start_idx = chunk_idx * chunk_size
                    end_idx = min((chunk_idx + 1) * chunk_size, num_items)

                    # Compute predictions for this chunk of items
                    chunk_preds = t.mm(
                        usrEmbeds[usr],
                        t.transpose(itmEmbeds[start_idx:end_idx], 1, 0),
                    )
                    chunk_mask = trnMask[:, start_idx:end_idx]
                    chunk_preds = chunk_preds * (1 - chunk_mask) - chunk_mask * 1e8

                    # Get topK from this chunk only
                    chunk_k = min(topk_per_chunk, end_idx - start_idx)
                    chunk_topk_scores, chunk_topk_locs = t.topk(
                        chunk_preds, chunk_k, dim=1
                    )

                    # Adjust indices to global item indices
                    chunk_topk_locs = chunk_topk_locs + start_idx

                    all_topk_scores.append(chunk_topk_scores)
                    all_topk_indices.append(chunk_topk_locs)

                    # Free chunk memory immediately
                    del chunk_preds, chunk_mask

                # Merge all chunk topK to get final topK
                all_topk_scores = t.cat(
                    all_topk_scores, dim=1
                )  # Much smaller: (batch, k*num_chunks)
                all_topk_indices = t.cat(all_topk_indices, dim=1)

                # Get final topK from merged candidates
                final_scores, final_locs_in_candidates = t.topk(
                    all_topk_scores, args.topk, dim=1
                )

                # Map back to actual item indices
                topLocs = t.gather(all_topk_indices, 1, final_locs_in_candidates)

                recall, ndcg = self.calcRes(
                    topLocs.cpu().numpy(), self.handler.tstLoader.dataset.tstLocs, usr
                )
                epRecall += recall
                epNdcg += ndcg
                log(
                    "Steps %d/%d: recall = %.2f, ndcg = %.2f          "
                    % (i, steps, recall, ndcg),
                    save=False,
                    oneline=True,
                )

                del all_topk_scores, all_topk_indices, topLocs, usrEmbeds, itmEmbeds
                if i % 10 == 0:  # Every 10 batches
                    t.cuda.empty_cache()
                    gc.collect()

            ret = dict()
            ret["Recall"] = epRecall / num
            ret["NDCG"] = epNdcg / num

            return ret

    def calcRes(self, topLocs, tstLocs, batIds):
        assert topLocs.shape[0] == len(batIds)
        allRecall = allNdcg = 0
        recallBig = 0
        ndcgBig = 0
        for i in range(len(batIds)):
            temTopLocs = list(topLocs[i])
            temTstLocs = tstLocs[batIds[i]]
            tstNum = len(temTstLocs)
            maxDcg = np.sum(
                [
                    np.reciprocal(np.log2(loc + 2))
                    for loc in range(min(tstNum, args.topk))
                ]
            )
            recall = dcg = 0
            for val in temTstLocs:
                if val in temTopLocs:
                    recall += 1
                    dcg += np.reciprocal(np.log2(temTopLocs.index(val) + 2))
            recall = recall / tstNum
            ndcg = dcg / maxDcg
            allRecall += recall
            allNdcg += ndcg
        return allRecall, allNdcg

    def saveHistory(self):
        if args.epoch == 0:
            return
        with open("./History/" + args.save_path + ".his", "wb") as fs:
            pickle.dump(self.metrics, fs)

        content = {
            "model": self.model,
        }
        t.save(content, "./Models/" + args.save_path + ".mod")
        log("Model Saved: %s" % args.save_path)

    def loadModel(self):
        ckp = t.load("./Models/" + args.load_model + ".mod")
        self.model = ckp["model"]
        self.opt = t.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)

        with open("./History/" + args.load_model + ".his", "rb") as fs:
            self.metrics = pickle.load(fs)
        log("Model Loaded")


if __name__ == "__main__":
    os.makedirs("History", exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    setproctitle.setproctitle("proc_title")
    logger.saveDefault = True

    log("Start")
    handler = DataHandler()
    handler.LoadData()
    log("Load Data")
    coach = Coach(handler)

    if args.test_only:
        log("Running in TEST-ONLY mode")
        coach.testOnly()
    else:
        coach.run()
