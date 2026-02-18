import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { CLIENT_ID, CLIENT_SECRET, AUTH_ENDPOINT, API_BASE_URL } from '../config';
import trackUris from '../tracks.json';
import '../App.css';

function Home({ addToPlaylist }) {
  const [token, setToken] = useState('');
  const [tracks, setTracks] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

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
        setError('Failed to authenticate with Spotify.');
        setLoading(false);
      }
    };

    fetchToken();
  }, []);

  useEffect(() => {
    const fetchTracks = async () => {
      if (!token) return;

      try {
        const trackIds = trackUris.map(uri => uri.split(':')[2]).join(',');
        const response = await axios.get(`${API_BASE_URL}/tracks`, {
          headers: {
            Authorization: `Bearer ${token}`,
          },
          params: {
            ids: trackIds,
          },
        });

        setTracks(response.data.tracks);
        setLoading(false);
      } catch (err) {
        console.error('Error fetching tracks:', err);
        setError('Failed to fetch tracks.');
        setLoading(false);
      }
    };

    fetchTracks();
  }, [token]);

  if (loading && !error) return <div className="loading">Loading tracks...</div>;

  return (
    <div className="page-container">
      <h1>Spotify</h1>
      {error && <div className="error-message">{error}</div>}
      <div className="track-list">
        {tracks.map(track => (
          <div key={track.id} className="track-card">
            <div className="track-image">
              <img src={track.album.images[0]?.url} alt={track.name} />
            </div>
            <div className="track-info">
              <h2>{track.name}</h2>
              <p>{track.artists.map(a => a.name).join(', ')}</p>
              <p className="album-name">{track.album.name}</p>
            </div>
            <div className="track-actions">
              <button 
                className="add-button"
                onClick={() => addToPlaylist(track)}
              >
                +
              </button>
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
    </div>
  );
}

export default Home;
