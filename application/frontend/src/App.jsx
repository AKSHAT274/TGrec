import React, { useState } from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import Home from './pages/Home';
import Recommendations from './pages/Recommendations';
import './App.css';

function App() {
  const [playlist, setPlaylist] = useState([]);

  const addToPlaylist = (track) => {
    // Prevent duplicates
    if (!playlist.find(t => t.id === track.id)) {
      setPlaylist([...playlist, track]);
    }
  };

  return (
    <Router>
      <div className="app-container">
        <nav className="navbar">
          <Link to="/" className="nav-link">Home</Link>
          <Link to="/recommendations" className="nav-link">
            Recommendations ({playlist.length})
          </Link>
        </nav>
        
        <Routes>
          <Route path="/" element={<Home addToPlaylist={addToPlaylist} />} />
          <Route path="/recommendations" element={<Recommendations playlist={playlist} />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;
