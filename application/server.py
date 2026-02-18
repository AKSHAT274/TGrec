import os
import torch as t
import numpy as np
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from Params import args
from Model import TGrec
from DataHandler import DataHandler
from Utils.TimeLogger import log

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

class RecommendationEngine:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.handler = None
        self.track_id_to_uri = {}
        self.track_uri_to_id = {}
        self.load_track_mappings()
        self.load_model()

    def load_track_mappings(self):
        log("Loading track ID mappings...")
        item_list_path = "Data/MPD/item_list.txt"
        with open(item_list_path, "r") as f:
            next(f)
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    uri = parts[0]
                    remap_id = int(parts[1])
                    self.track_id_to_uri[remap_id] = uri
                    self.track_uri_to_id[uri] = remap_id
        log(f"Loaded {len(self.track_id_to_uri)} track mappings")

    def load_model(self):
        log("Loading model and data...")
        self.handler = DataHandler()
        self.handler.LoadData()
        
        # Determine device
        if t.cuda.is_available():
            device = t.device("cuda")
        elif t.backends.mps.is_available():
            device = t.device("mps")
        else:
            device = t.device("cpu")
            
        log(f"Using device: {device}")

        ckp = t.load(
            "./Models/" + args.load_model + ".mod",
            map_location=lambda storage, loc: storage.cpu(),
            weights_only=False
        )
        self.model = ckp["model"]
        self.model.to(device)
        self.model.eval()
        log("Model loaded successfully")

    def get_recommendations(self, seed_track_uris, num_recommendations=500):
        # Convert URIs to IDs
        seed_track_ids = []
        for uri in seed_track_uris:
            if uri in self.track_uri_to_id:
                seed_track_ids.append(self.track_uri_to_id[uri])
            else:
                print(f"Warning: Seed track {uri} not found in mappings")

        with t.no_grad():
            usrEmbeds, itmEmbeds = self.model.predict(self.handler.torchBiAdj)
            
            # Use average of seed tracks for user embedding
            if len(seed_track_ids) > 0:
                seed_embeds = itmEmbeds[seed_track_ids]
                user_embed = seed_embeds.mean(dim=0, keepdim=True)
            else:
                # Random initialization or use global average if no seeds
                user_embed = itmEmbeds.mean(dim=0, keepdim=True)

            predictions = t.mm(user_embed, t.transpose(itmEmbeds, 1, 0))
            predictions = predictions.squeeze()

            if len(seed_track_ids) > 0:
                predictions[seed_track_ids] = -1e10

            topk_scores, topk_indices = t.topk(
                predictions, min(num_recommendations * 2, len(predictions))
            )

            recommendations = []
            seed_set = set(seed_track_ids)

            for idx in topk_indices.cpu().numpy():
                if int(idx) not in seed_set and int(idx) in self.track_id_to_uri:
                    recommendations.append(self.track_id_to_uri[int(idx)])
                    if len(recommendations) >= num_recommendations:
                        break
            
            return recommendations

# Global engine instance
engine = None

@app.route('/recommend', methods=['POST'])
def recommend():
    global engine
    if engine is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.json
    seed_tracks = data.get('seed_tracks', [])
    
    if not seed_tracks:
        return jsonify({"error": "No seed tracks provided"}), 400

    try:
        recommendations = engine.get_recommendations(seed_tracks)
        return jsonify({"recommendations": recommendations})
    except Exception as e:
        log(f"Error generating recommendations: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model_loaded": engine is not None})

if __name__ == '__main__':
    # Initialize engine
    # Ensure args are set correctly for loading
    args.load_model = "mpd_TGrec"
    # We might need to set other args that DataHandler uses if they aren't defaults
    
    engine = RecommendationEngine(args.load_model)
    
    # Run server
    app.run(host='0.0.0.0', port=5002, debug=False)
