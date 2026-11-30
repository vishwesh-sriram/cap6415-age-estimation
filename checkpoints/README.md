# Checkpoints

Trained model files (`*.joblib`) are **not** stored in Git because they contain features derived from the
competition images, and those images may not be redistributed.

Recreate the final model with:

```bash
bash scripts/extract_all.sh          # pretrained-model embeddings (about 15 min on an Apple M4)
python scripts/train_final.py --config configs/best.yaml
```

`results/final_model_info.json` records the SHA-256 hash of the model file produced on the author's machine.

## Third-party face detector

`scripts/make_face_crops.py` needs OpenCV's YuNet face detector (MIT licence), which is not committed:

```bash
mkdir -p checkpoints/third_party
curl -L -o checkpoints/third_party/face_detection_yunet_2023mar.onnx \
  https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
shasum -a 256 checkpoints/third_party/face_detection_yunet_2023mar.onnx
# expected: 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
```
