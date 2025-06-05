# Model configuration files

Models folder contains configuration files for implemented model backbones.

## Model ConfigDict structure
- backbone
  - name
  - frozen
- model_name
- device - automatically selects cuda if it is available otherwise defaults to cpu
- input_size - accepted image size 

## Example ConfigDict
    RESNET50LINEARCONFIG = ConfigDict(
    {
        "backbone": ConfigDict({"name": "resnet50", "frozen": True}),
        "model_name": "finetune",
        "device": _my_device,
        "input_size": 240,
    })
