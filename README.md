# Battery Capacity Prediction via Symbolic Regression

## Overview
Predict lithium-ion battery capacity using **Genetic Programming (GP)**.  
Generates symbolic expressions to fit capacity degradation curves and visualize results.

## Features
- Arithmetic, trigonometric functions, and random constants
- Huber + MAE combined loss
- GP expression tree visualization
- Supports multiple experiments with result statistics

## Project Structure
```
.
├── cfgs/
│   └── cell.yaml          # Configuration file
├── data/
│   └── known_points.csv   # Known capacity points
├── result/                # Output directory
├── main.py                # Main program
├── config.py              # Configuration loader
├── experiment/
│   └── model_method/
│       └── exp_model.py  # Experiment models
└── README.md
```



## Requirements
- Python >= 3.9  
- numpy, pandas, matplotlib, scipy, scikit-learn, deap, networkx, pygraphviz, torch

```bash
pip install numpy pandas matplotlib scipy scikit-learn deap networkx pygraphviz torch
```

## Usage

1. Prepare data in `data/known_points.csv` (columns: `index,value`)

2. Run symbolic regression:
```bash
python main.py --model_file cfgs/cell.yaml
```
3. Outputs:
- Best GP individual and stats in console
- GP expression tree visualization
- True vs predicted capacity curves

## Notes
- Ensure pygraphviz is installed for tree visualization
- GP parameters (population, max height, mutation rate) can be set in YAML