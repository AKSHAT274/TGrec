import torch
from torch import nn
import torch.nn.functional as F
from Params import args
from Utils.Utils import pairPredict
from Transformer import TransformerEncoderLayer

class TGrec(nn.Module):
    def __init__(self):
        super(TGrec, self).__init__()

        self.user_embeding = nn.Parameter(nn.init.xavier_uniform_(torch.empty(args.user, args.latdim)))
        self.item_embeding = nn.Parameter(nn.init.xavier_uniform_(torch.empty(args.item, args.latdim)))
        self.user_transformer_encoder = TransformerEncoderLayer(d_model=args.latdim, num_heads=args.num_head, dropout=args.dropout)
        self.item_transformer_encoder = TransformerEncoderLayer(d_model=args.latdim, num_heads=args.num_head, dropout=args.dropout)
    

    def user_transformer_layer(self, embeds, mask=None):
        assert len(embeds.shape) <= 3, "Shape Error, embed shape is {}, out of size!".format(embeds.shape)
        if len(embeds.shape) == 2:
            embeds = embeds.unsqueeze(dim=0)
            embeds = self.user_transformer_encoder(embeds, mask)
            embeds = embeds.squeeze()
        else:
            embeds = self.user_transformer_encoder(embeds, mask)
        
        return embeds
    
    
    def item_transformer_layer(self, embeds, mask=None):
        assert len(embeds.shape) <= 3, "Shape Error, embed shape is {}, out of size!".format(embeds.shape)
        if len(embeds.shape) == 2:
            embeds = embeds.unsqueeze(dim=0)
            embeds = self.item_transformer_encoder(embeds, mask)
            embeds = embeds.squeeze()
        else:
            embeds = self.item_transformer_encoder(embeds, mask)
        
        return embeds
    

    def gnn_message_passing(self, adj, embeds):
        return torch.spmm(adj, embeds)
    

    def forward(self, adj):
        embeds = [torch.concat([self.user_embeding, self.item_embeding], dim=0)]     
        for i in range(args.block_num):
            tmp_embeds = self.gnn_message_passing(adj, embeds[-1])
            tmp_user_embeds = tmp_embeds[:args.user]
            tmp_item_embeds = tmp_embeds[args.user:]
            tmp_user_embeds = self.user_transformer_layer(tmp_user_embeds)
            tmp_item_embeds = self.item_transformer_layer(tmp_item_embeds)
            tmp_user_embeds += tmp_embeds[:args.user]
            tmp_item_embeds += tmp_embeds[args.user:]
        
            tmp_embeds = torch.concat([tmp_user_embeds, tmp_item_embeds], dim=0)
            
            embeds.append(tmp_embeds)

        embeds = sum(embeds)
        user_embeds = embeds[:args.user]
        item_embeds = embeds[args.user:]
        return embeds, user_embeds, item_embeds

    def bprLoss(self, user_embeding, item_embeding, ancs, poss, negs):
        ancEmbeds = user_embeding[ancs]
        posEmbeds = item_embeding[poss]
        negEmbeds = item_embeding[negs]
        scoreDiff = pairPredict(ancEmbeds, posEmbeds, negEmbeds)
        bprLoss = - ((scoreDiff).sigmoid() + 1e-6).log().mean()
        return bprLoss
    
    def calcLosses(self, ancs, poss, negs, adj):
        embeds = self.forward(adj)[0]
        user_embeding, item_embeding = embeds[:args.user], embeds[args.user:]

        bprLoss = self.bprLoss(user_embeding, item_embeding, ancs, poss, negs) + self.bprLoss(user_embeding, item_embeding, ancs, poss, negs)
        return bprLoss
    
    def predict(self, adj):
        _, user_embeds, item_embeds = self.forward(adj)
        return user_embeds, item_embeds