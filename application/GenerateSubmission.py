import torch as t
import numpy as np
import pickle
import json
import gzip
from Params import args
from Model import TGrec
from DataHandler import DataHandler
from Main import Coach
from Utils.TimeLogger import log
import os
from tqdm import tqdm


class SubmissionGenerator:
    def __init__(self, model_path, team_name, team_email):
        """
        Initialize the submission generator

        Args:
            model_path: Path to the saved model file
            team_name: Team name for submission
            team_email: Contact email for submission
        """
        self.model_path = model_path
        self.team_name = team_name
        self.team_email = team_email
        self.model = None
        self.handler = None
        self.track_id_to_uri = {}  # Maps remapped IDs to original Spotify URIs
        self.track_uri_to_id = {}  # Maps Spotify URIs to remapped IDs

    def load_track_mappings(self):
        """Load track ID to URI mappings from item_list.txt"""
        log("Loading track ID mappings...")
        item_list_path = "Data/MPD/item_list.txt"

        with open(item_list_path, "r") as f:
            # Skip header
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
        """Load the trained model and data handler"""
        log("Loading model and data...")

        self.handler = DataHandler()
        self.handler.LoadData()
        device = t.device("cuda" if t.cuda.is_available() else "mps" if t.backends.mps.is_available() else "cpu")
        ckp = t.load(
            "./Models/" + args.load_model + ".mod",
            map_location=lambda storage, loc: storage.cpu(),
            weights_only=False
        )
        self.model = ckp["model"]
        self.model.to(device)
        self.model.eval()  # Set to evaluation mode

        log("Model loaded successfully")

    def load_challenge_dataset(self, challenge_path):
        """
        Load the challenge dataset from JSON file

        Args:
            challenge_path: Path to challenge dataset JSON file

        Returns:
            List of playlists from the challenge set
        """
        log(f"Loading challenge dataset from {challenge_path}...")

        with open(challenge_path, "r") as f:
            challenge_data = json.load(f)

        if isinstance(challenge_data, list):
            playlists = challenge_data
        else:
            playlists = challenge_data.get("playlists", [])

        log(f"Loaded {len(playlists)} challenge playlists")

        return playlists

    def get_recommendations_for_user(
        self, user_id, seed_track_ids, num_recommendations=500
    ):
        """
        Generate recommendations for a single user/playlist

        Args:
            user_id: The user ID (for existing users) or None (for new users)
            seed_track_ids: List of seed track IDs to exclude from recommendations
            num_recommendations: Number of recommendations to generate (default: 500)

        Returns:
            List of recommended track IDs (in ranked order)
        """
        with t.no_grad():
            # Get embeddings
            usrEmbeds, itmEmbeds = self.model.predict(self.handler.torchBiAdj)

            if user_id is not None and user_id < usrEmbeds.shape[0]:
                # Existing user - use their learned embedding
                user_embed = usrEmbeds[user_id : user_id + 1]
            else:
                # New user or title-only scenario
                # Use average of seed tracks if available, otherwise random popular tracks
                if len(seed_track_ids) > 0:
                    # Average embedding of seed tracks
                    seed_embeds = itmEmbeds[seed_track_ids]
                    user_embed = seed_embeds.mean(dim=0, keepdim=True)
                else:
                    # Random initialization or use global average
                    user_embed = itmEmbeds.mean(dim=0, keepdim=True)

            # Compute predictions for all items
            predictions = t.mm(user_embed, t.transpose(itmEmbeds, 1, 0))
            predictions = predictions.squeeze()

            # Mask out seed tracks
            if len(seed_track_ids) > 0:
                predictions[seed_track_ids] = -1e10

            # Get top-k recommendations
            # We get more than needed to handle potential duplicates
            topk_scores, topk_indices = t.topk(
                predictions, min(num_recommendations * 2, len(predictions))
            )

            # Convert to list and remove seed tracks
            recommendations = []
            seed_set = set(seed_track_ids)

            for idx in topk_indices.cpu().numpy():
                if int(idx) not in seed_set and int(idx) in self.track_id_to_uri:
                    recommendations.append(int(idx))
                    if len(recommendations) >= num_recommendations:
                        break

            # If we don't have enough recommendations, fill with random popular tracks
            if len(recommendations) < num_recommendations:
                log(
                    f"Warning: Only found {len(recommendations)} recommendations, filling with popular tracks"
                )
                # Get all track IDs and shuffle
                all_tracks = list(range(len(self.track_id_to_uri)))
                np.random.shuffle(all_tracks)

                for track_id in all_tracks:
                    if track_id not in seed_set and track_id not in recommendations:
                        recommendations.append(track_id)
                        if len(recommendations) >= num_recommendations:
                            break

            return recommendations[:num_recommendations]

    def process_playlist(self, playlist):
        """
        Process a single playlist from the challenge set and generate recommendations

        Args:
            playlist: Playlist dictionary from challenge dataset

        Returns:
            Tuple of (playlist_id, list of 500 track URIs)
        """
        pid = playlist["pid"]
        playlist_title = playlist.get("name", "")
        seed_tracks = playlist.get("tracks", [])
        num_samples = playlist.get("num_samples", 0)

        # Extract seed track URIs and convert to IDs
        seed_track_uris = [track["track_uri"] for track in seed_tracks]
        seed_track_ids = []

        for uri in seed_track_uris:
            if uri in self.track_uri_to_id:
                seed_track_ids.append(self.track_uri_to_id[uri])
            else:
                log(
                    f"Warning: Seed track {uri} not found in track mappings for playlist {pid}"
                )

        # Log scenario type for debugging
        has_title = bool(playlist_title)
        scenario_desc = f"PID {pid}: "
        if has_title and num_samples == 0:
            scenario_desc += "Title only"
        elif has_title and num_samples > 0:
            scenario_desc += f"Title + {num_samples} tracks"
        elif not has_title and num_samples > 0:
            scenario_desc += f"{num_samples} tracks only (no title)"
        else:
            scenario_desc += "Unknown scenario"

        # For simplicity, we'll use a pseudo user_id based on playlist characteristics
        # In a real scenario, you might map playlists to users or use content-based features
        user_id = None  # Treat as new user

        # Generate recommendations
        recommended_ids = self.get_recommendations_for_user(
            user_id, seed_track_ids, num_recommendations=500
        )

        # Convert IDs back to URIs
        recommended_uris = [
            self.track_id_to_uri[track_id]
            for track_id in recommended_ids
            if track_id in self.track_id_to_uri
        ]

        # Ensure we have exactly 500 recommendations (deduplication)
        recommended_uris = list(
            dict.fromkeys(recommended_uris)
        )  # Remove duplicates while preserving order

        # Fill to 500 if needed
        if len(recommended_uris) < 500:
            # Add random tracks that aren't in seed or recommendations
            all_uris = list(self.track_uri_to_id.keys())
            np.random.shuffle(all_uris)

            seed_uri_set = set(seed_track_uris)
            rec_uri_set = set(recommended_uris)

            for uri in all_uris:
                if uri not in seed_uri_set and uri not in rec_uri_set:
                    recommended_uris.append(uri)
                    if len(recommended_uris) >= 500:
                        break

        return pid, recommended_uris[:500]

    def generate_submission(self, challenge_path, output_path="submission.csv"):
        """
        Generate the complete submission file

        Args:
            challenge_path: Path to the challenge dataset JSON file
            output_path: Output path for the submission file
        """
        log("Starting submission generation...")

        # Load everything
        self.load_track_mappings()
        self.load_model()
        playlists = self.load_challenge_dataset(challenge_path)

        # Show GPU memory before processing
        if t.cuda.is_available():
            log(
                f"GPU Memory before processing: {t.cuda.memory_allocated() / 1024**3:.2f} GB allocated, "
                f"{t.cuda.memory_reserved() / 1024**3:.2f} GB reserved"
            )

        # Generate recommendations for all playlists
        log("Generating recommendations for all playlists...")

        results = []
        for playlist in tqdm(playlists, desc="Processing playlists"):
            pid, recommendations = self.process_playlist(playlist)
            results.append((pid, recommendations))

        # Show GPU memory after processing
        if t.cuda.is_available():
            log(
                f"GPU Memory after processing: {t.cuda.memory_allocated() / 1024**3:.2f} GB allocated, "
                f"{t.cuda.memory_reserved() / 1024**3:.2f} GB reserved"
            )

        # Write submission file
        log(f"Writing submission file to {output_path}...")

        with open(output_path, "w", encoding="utf-8") as f:
            # Write header
            f.write(f"team_info, {self.team_name}, {self.team_email}\n")

            # Write recommendations for each playlist
            for pid, recommendations in sorted(results, key=lambda x: x[0]):
                # Ensure exactly 500 tracks
                assert (
                    len(recommendations) == 500
                ), f"Playlist {pid} has {len(recommendations)} tracks instead of 500"

                # Ensure no duplicates
                assert len(recommendations) == len(
                    set(recommendations)
                ), f"Playlist {pid} has duplicate tracks"

                # Write line
                line = f"{pid}, " + ", ".join(recommendations)
                f.write(line + "\n")

        log(f"Submission file generated successfully: {output_path}")
        log(f"Total playlists processed: {len(results)}")


def main():
    """Main function to generate submission"""

    # Configuration
    TEAM_NAME = "Eccentrics"
    TEAM_EMAIL = "221210014@nitdelhi.ac.in"
    MODEL_PATH = "mpd_TGrec"  # Model file name (without .mod extension)
    CHALLENGE_PATH = "challenge_set.json"  # Path to challenge dataset
    OUTPUT_PATH = "submission.csv"

    # Check if challenge dataset exists
    if not os.path.exists(CHALLENGE_PATH):
        log(f"ERROR: Challenge dataset not found at {CHALLENGE_PATH}")
        log(
            "Please download the challenge dataset and place it in the Data/MPD/ directory"
        )
        return

    # Create generator
    generator = SubmissionGenerator(MODEL_PATH, TEAM_NAME, TEAM_EMAIL)

    # Generate submission
    generator.generate_submission(CHALLENGE_PATH, OUTPUT_PATH)

    log("Done!")


if __name__ == "__main__":
    # Set device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main()
