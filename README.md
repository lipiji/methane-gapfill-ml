# methane-gapfill-ml

AFM 补充实验一键运行（自动训练、评估、出图，中断后原命令续跑）：

```bash
python run_afm.py
```

直接使用现有 `data/<SiteID>/` 中的原始数据、训练/验证/测试划分和已保存模型，不需要 ZIP 或元数据。默认复用 17 站原气象变量组的可用基线，补齐缺失或不兼容的模型，并新增留一站跨站预训练及适配，新结果写到 `data/afm_runs/`。只检查用 `python run_afm.py --check`，本机小测试用 `python run_afm.py --smoke`。详见 [AFM 运行指南](docs/AFM_RUNBOOK.md)。

新增训练和预测继续调用 `fluxgapfill/models/transformer.py` 的 **FluxBERT / FluxGPT** 原训练循环、预处理、窗口和预测方法。已有模型按原 `n_train` 指定的文件加载，忽略额外旧模型，新增训练按 epoch 恢复。此前要求 ZIP 的外部协议保留为 `--protocol external`；旧 `train/test/gapfill` 入口继续可用。

传统基线若因旧 sklearn 等版本/API 不兼容而不能加载或预测，会按原训练划分补训到新结果目录并记录原因；兼容模型继续复用，原文件保留。`--check` 可只查看这份计划。

Python codebase for [our manuscript](https://authors.elsevier.com/a/1dNxrcFXJZ1gC) "Gap-filling eddy covariance methane fluxes: Comparison of machine learning model predictions and uncertainties at FLUXNET-CH4 wetlands".

This codebase implements the following features:
- [X] Data preprocessing
- [X] Model training
- [X] Model testing
- [X] Uncertainty estimation, calibration/sharpness, and post-processing calibration
- [X] Gap-filling a dataset with a trained model



## Jupyter Notebook Tutorial
https://github.com/stanfordmlgroup/methane-gapfill-ml/blob/master/fluxgapfill_tutorial.ipynb


## Installation
```Shell
pip install fluxgapfill
```


## Usage 
Prepare data in a CSV and include the following headers:
- `TIMESTAMP_END`: Format YYYYMMDDHHmm (e.g. 201312060030)
- `FCH4`: Methane flux in nmol m<sup>-2</sup> s<sup>-1</sup>
All other headers will be treated as input predictors.

Create a folder called `data/` and make another folder in `data/`
using the site ID (`data/{SiteID}/`). This is where all of the processed
data for the site will be written.

Place the CSV in this folder and name it `raw.csv`, so the full path to the
CSV should be `data/{SiteID}/raw.csv`, where `{SiteID}` should be replaced
with the actual ID of the site.

Preprocess the data
```Shell
python main.py preprocess
```

Train models
```Shell
python main.py train
```

Evaluate a trained model
```Shell
python main.py test
```

Gapfill using a trained model
```Shell
python main.py gapfill
```

Run all steps, including data preprocessing, model training, model evaluation, and gapfilling
```Shell
python main.py run_all
```

Run `python main.py {preprocess,train,test,gapfill} --help` for descriptions of all of the command-line arguments.

Example commands using the sample data in the repository:
```Shell
python main.py preprocess --sites NZKop --eval_frac 0.1 --n_train 10
python main.py train --sites NZKop --models [lasso,rf] --predictors_paths predictors/meteorlogical.txt
```
When specifying multiple values for a parameter, you can either use a comma-separated string or list syntax like in the above command.


## Contributions
This tool was developed by Jeremy Irvin, Yulun Zhou, Fred Lu, Vincent Liu, and Sharon Zhou.

## License

[Apache License 2.0](https://github.com/stanfordmlgroup/methane-gapfill-ml/blob/master/LICENSE).

## Citing
If you're using this codebase, please cite:

1) The Gapfilling Algorithm: 
Irvin, J., Zhou, S., McNicol, G., Lu, F., Liu, V., Fluet-Chouinard, E., ... &amp; Jackson, R. B. (2021). Gap-filling eddy covariance methane fluxes: Comparison of machine learning model predictions and uncertainties at FLUXNET-CH4 wetlands. Agricultural and Forest Meteorology, 308, 108528.

2) The Python-Toolkit:
In text: "We used the FluxGapfill python toolkit (Version 0.2.0; Irvin, et al, 2021) to complete our work."


References

Irvin, J., Zhou, Y., Lu, F., Liu, V., Zhou, S., McNicol, G., and Liu, J. (2021). FluxGapfill: A Python Interface for Machine-learning Driven Methane Gap-filling. Version 0.2.0. Zenodo. https://doi.org/10.5281/zenodo.5515761. Accessed 2021-09-19.
