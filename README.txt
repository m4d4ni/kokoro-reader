KOKORO READER: YOUR OWN COPY
============================

This folder is the whole app. It is a set of plain web files, so any free
static web host can serve it. Once it is online, open it in Safari on your
iPhone and add it to the Home Screen. No Claude account is needed.

Books, your reading positions and the voice model are stored on the phone
only. Nothing is uploaded to the host.


OPTION A: GITHUB PAGES (free, stays online)
-------------------------------------------
1. Sign in at github.com (or create a free account).
2. Click "+" (top right) > New repository.
   Name: kokoro-reader. Choose Public (free Pages needs a public repository).
   Click Create repository.
3. On the new repository page, click "uploading an existing file".
4. In Finder, open this unzipped folder, select EVERYTHING inside it
   (index.html, the lib, model and voices folders, and the other files),
   and drag it into the browser window. Wait for all files to upload,
   then click "Commit changes".
5. Go to Settings > Pages. Under "Build and deployment", set
   Source: Deploy from a branch, Branch: main, Folder: / (root). Save.
6. After a minute or two the page shows your address, for example
   https://YOUR-NAME.github.io/kokoro-reader/

Note: a public repository means anyone who finds the address can open the
app. They only see the empty app; your books never leave your phone.


OPTION B: NETLIFY DROP (quickest)
---------------------------------
1. Go to https://app.netlify.com/drop and sign up for a free account.
2. Drag this unzipped folder onto the page.
3. You get an address like https://something.netlify.app
   (you can rename it in Site settings).


ON YOUR IPHONE
--------------
1. Open the address in Safari.
2. Tap ••• (bottom right) > Share > Add to Home Screen.
   Keep "Open as Web App" on, then tap Add.
3. Open Kokoro Reader from the Home Screen, download the voice once,
   and import your PDFs or audiobooks.

After the first visit the app opens even without internet.
Note: this copy has its own storage, separate from the Claude version,
so import your books again here.


UPDATING LATER
--------------
Replace the changed files on your host (GitHub: upload them again and
commit). If you change any .js file, also change the version name on the
first lines of sw.js (kokoro-reader-v1 > kokoro-reader-v2) so phones pick
up the new files.


WHAT IS INSIDE
--------------
index.html            the app
kokoro-core.js        text to speech pipeline
tts-worker.js         voice engine that runs in the background
sw.js                 makes the app open offline
manifest.webmanifest  app name and icon for the Home Screen
lib/                  ONNX Runtime Web, PDF.js, eSpeak NG phonemizer
model/                Kokoro-82M voice model (8-bit), in 4 parts
voices/               28 English voices

Credits: Kokoro-82M by hexgrad (Apache 2.0); kokoro-js (Apache 2.0);
ONNX Runtime Web (MIT); PDF.js (Apache 2.0); eSpeak NG (GPL 3).
