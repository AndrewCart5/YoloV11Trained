#                                           YoloV11Trained
The trained weights for a yolov11 model trained to detect 

## Training, validation, and testing

`train_validate.py` contains the code to train, validate, and test a YOLO11
object detection model. It trains for 20 epochs, validates during training,
then reports validation and test mAP metrics.

Install PyTorch and Ultralytics, and provide a dataset YAML file with `train`,
`val`, and `test` splits, class names, and paths to the labeled dataset. The
dataset and YAML file are not included in this repository.

```bash
pip install torch ultralytics
python train_validate.py --data /path/to/dataset.yaml
```

By default, training starts from `yolo11n.pt`. To fine-tune the weights in this
repository instead, add `--model best.pt`. CUDA is used when available;
otherwise training runs on the CPU.
