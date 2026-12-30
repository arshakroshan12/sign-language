# Sign Lab

[Open the live demo](https://arshakroshan12.github.io/sign-language/)

Sign Lab turns one-handed fingerspelling poses into an editable transcript. Start the camera and hold a sign steady for about 1.5 seconds, or try the recorded **HELLO** sample without camera permission. Use the transcript controls to edit, copy, or read the result aloud.

MediaPipe tracks 21 landmarks on one hand. The project’s trained Keras CNN classifies their x/y coordinates after standardization. The GitHub Pages version runs the exported CNN in JavaScript and processes camera frames entirely in the browser. The camera mode loads MediaPipe and its hand tracker from jsDelivr and Google’s model storage.

The model has A–Z and space classes. It classifies single hand poses, so letters with motion such as J and Z can be unreliable. Accuracy will vary with lighting, viewpoint, and signing style.

## Run locally

From the repository root, serve the static site over localhost.

```sh
python3 -m http.server 8000 --directory docs
```

Open [localhost:8000](http://localhost:8000). GitHub Pages serves the same files from `main`, in the `docs` directory.

## Training and model export

`training/cnn.ipynb` contains the original training workflow. To retrain, place your local `hand_keypoints.csv` beside the notebook and run the training and export cells. The CSV needs `folder`, `filename`, and the 42 coordinate columns `x0`, `y0` through `x20`, `y20`. The notebook also includes the original optional OpenCV webcam example.

To regenerate the site’s model files from your own trained HDF5 model and scikit-learn preprocessing files, install `h5py`, `joblib`, `numpy`, and `scikit-learn` (the original scaler was saved with scikit-learn 1.4.2). Then run the exporter with the directory containing `hand_sign_cnn_model.h5`, `scaler.pkl`, and `alphabet_mapping.pkl`.

```sh
python3 training/export_browser.py /path/to/trained-model docs/assets
```

The repository includes the browser weights, preprocessing metadata, and a small set of recorded landmark examples for the demo. Keep the training CSV and Python-generated model files local.
