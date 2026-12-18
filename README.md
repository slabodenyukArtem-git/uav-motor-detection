# UAV Motor Error Detection

AI agent for motor error detection using ML and wear simulation.

## Features
- Realistic motor wear simulation (exponential/linear degradation)
- Feature extraction (FFT, statistics, kurtosis, crest factor)
- ML classifier (RandomForest) for error detection
- Health monitoring and remaining useful life estimation
- Diagnostic reports with maintenance recommendations

## Installation
```powershell
pip install numpy scipy scikit-learn
```

## Usage
```powershell
python -m pytest tests/ -v
```

## Tests
23 tests passing.
