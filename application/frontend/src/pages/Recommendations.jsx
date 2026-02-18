import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { CLIENT_ID, CLIENT_SECRET, AUTH_ENDPOINT, API_BASE_URL } from '../config';
import '../App.css';

function Recommendations({ playlist }) {
  const [token, setToken] = useState('');
  const [recommendations, setRecommendations] = useState([]);
  const [displayedTracks, setDisplayedTracks] = useState([]);
  const [page, setPage] = useState(0);
  const [loading, setLoading] = useState(false);
  const [fetchingTracks, setFetchingTracks] = useState(false);
  const [error, setError] = useState(null);

  const ITEMS_PER_PAGE = 10;

  useEffect(() => {
    const fetchToken = async () => {
      try {
        const params = new URLSearchParams();
        params.append('grant_type', 'client_credentials');
        params.append('client_id', CLIENT_ID);
        params.append('client_secret', CLIENT_SECRET);

        const response = await axios.post(AUTH_ENDPOINT, params, {
          headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
          },
        });

        setToken(response.data.access_token);
      } catch (err) {
        console.error('Error fetching token:', err);
      }
    };

    fetchToken();
  }, []);

  const handleRecommend = async () => {
    if (playlist.length === 0) {
      alert("Please add songs to the playlist first!");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      // 1. Get recommendation IDs from backend
      const response = await axios.post('http://localhost:5002/recommend', {
        seed_tracks: playlist.map(track => track.uri) // Send URIs like "spotify:track:..."
      });

      const recUris = response.data.recommendations;
      
      // 2. Fetch track metadata from Spotify for all recommendations
      // We need to do this in batches because Spotify API has limits (usually 50 at a time)
      setRecommendations(recUris);
      setPage(0);
      await fetchTrackMetadata(recUris.slice(0, ITEMS_PER_PAGE));
      
    } catch (err) {
      console.error("Error getting recommendations:", err);
      setError("Failed to generate recommendations. Ensure backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const fetchTrackMetadata = async (uris) => {
    if (!token || uris.length === 0) return;
    
    setFetchingTracks(true);
    try {
      // Extract IDs from URIs
      const ids = uris.map(uri => uri.split(':')[2]).join(',');
      
      const response = await axios.get(`${API_BASE_URL}/tracks`, {
        headers: {
          Authorization: `Bearer ${token}`,
        },
        params: {
          ids: ids,
        },
      });
      
      setDisplayedTracks(response.data.tracks);
    } catch (err) {
      console.error("Error fetching track metadata:", err);
      setError("Failed to load track details.");
    } finally {
      setFetchingTracks(false);
    }
  };

  const handleNext = () => {
    const nextPage = page + 1;
    const start = nextPage * ITEMS_PER_PAGE;
    const end = start + ITEMS_PER_PAGE;
    
    if (start < recommendations.length) {
      setPage(nextPage);
      fetchTrackMetadata(recommendations.slice(start, end));
    }
  };

  const handlePrev = () => {
    const prevPage = page - 1;
    if (prevPage >= 0) {
      const start = prevPage * ITEMS_PER_PAGE;
      const end = start + ITEMS_PER_PAGE;
      setPage(prevPage);
      fetchTrackMetadata(recommendations.slice(start, end));
    }
  };

  return (
    <div className="page-container">
      <h1>Your Playlist & Recommendations</h1>
      
      <div className="playlist-section">
        <h2>Selected Songs ({playlist.length})</h2>
        {playlist.length === 0 ? (
          <p>No songs added yet. Go to Home to add songs.</p>
        ) : (
          <div className="mini-track-list">
            {playlist.map((track, index) => (
              <div key={`${track.id}-${index}`} className="mini-track-card">
                 <img src={track.album.images[2]?.url} alt={track.name} />
                 <span>{track.name} - {track.artists[0].name}</span>
              </div>
            ))}
          </div>
        )}
        
        <button 
          className="recommend-button" 
          onClick={handleRecommend}
          disabled={loading || playlist.length === 0}
        >
          {loading ? 'Generating...' : 'RECOMMEND'}
        </button>
      </div>

      {error && <div className="error-message">{error}</div>}

      {recommendations.length > 0 && (
        <div className="results-section">
          <h2>Recommendations ({recommendations.length})</h2>
          <div className="pagination-controls">
            <button onClick={handlePrev} disabled={page === 0 || fetchingTracks}>Previous</button>
            <span>Page {page + 1} of {Math.ceil(recommendations.length / ITEMS_PER_PAGE)}</span>
            <button onClick={handleNext} disabled={(page + 1) * ITEMS_PER_PAGE >= recommendations.length || fetchingTracks}>Next</button>
          </div>

          {fetchingTracks ? (
            <div className="loading">Loading details...</div>
          ) : (
            <div className="track-list">
              {displayedTracks.map(track => (
                <div key={track.id} className="track-card">
                  <div className="track-image">
                    <img src={track.album.images[0]?.url} alt={track.name} />
                  </div>
                  <div className="track-info">
                    <h2>{track.name}</h2>
                    <p>{track.artists.map(a => a.name).join(', ')}</p>
                    <p className="album-name">{track.album.name}</p>
                  </div>
                  <div className="track-player">
                    <iframe
                      src={`https://open.spotify.com/embed/track/${track.id}?utm_source=generator`}
                      width="100%"
                      height="80"
                      frameBorder="0"
                      allowFullScreen=""
                      allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture"
                      loading="lazy"
                    ></iframe>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default Recommendations;
