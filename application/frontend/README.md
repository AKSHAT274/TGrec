# Spotify Top 10 Tracks Viewer

This is a React application that displays a list of Spotify tracks with their album art and an embedded player.

## Setup Instructions

1.  **Install Dependencies**
    ```bash
    cd frontend
    npm install
    ```

2.  **Configure Spotify Credentials**
    To fetch track data, you need to provide your Spotify Client ID and Client Secret.

    - Go to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
    - Log in with your Spotify account.
    - Click **"Create App"**.
    - Enter an App Name (e.g., "Top 10 Viewer") and App Description.
    - "Redirect URI" is not strictly required for this Client Credentials flow, but you can add `http://localhost:5173`.
    - Click **"Save"**.
    - In your new app's settings, find the **Client ID** and **Client Secret**.
    - Open `src/config.js` in this project.
    - Replace the placeholder values (or existing values) with your actual credentials:
      ```javascript
      export const CLIENT_ID = 'YOUR_CLIENT_ID';
      export const CLIENT_SECRET = 'YOUR_CLIENT_SECRET';
      ```

3.  **Run the Application**
    ```bash
    npm run dev
    ```
    Open your browser to the URL shown (usually `http://localhost:5173`).

## Features

- **Authentication**: Uses Spotify's Client Credentials Flow to authenticate.
- **Track Display**: Shows album art, track name, artist, and album name.
- **Playback**: Embeds the Spotify Web Player for 30-second previews (or full play if logged in user has Premium).

## Modifying Tracks

The list of tracks is stored in `src/tracks.json`. You can update this file with different Spotify Track URIs to change the playlist.
