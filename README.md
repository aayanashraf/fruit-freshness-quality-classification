# Fruit Freshness and Quality Classification System

Deep learning project, Department of Data Science, The Islamia University of Bahawalpur.

**Team**
- Muhammad Aayan Ashraf (F23BDATS1E01028)
- Muhammad Abdullah Khan (F23BDATS1E01038)

**Submitted to:** Muhammad Sohail Sajid

## Features
- Identifies apple, banana and orange, and rejects other objects ("not a fruit")
- Fresh or rotten
- Quality grade: Good, Bad or Mixed
- Photo upload or camera, Grad-CAM heatmap and prediction chart

## Models (MobileNetV2, transfer learning + fine-tuning of last 30 layers)
| Model | Classes | Data |
|---|---|---|
| `model.keras` | 6 fruit/freshness classes + not a fruit | [Fresh and rotten fruits](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification), [Natural Images](https://www.kaggle.com/datasets/prasunroy/natural-images) |
| `quality_model.keras` | Bad, Good, Mixed | [FruitNet](https://www.kaggle.com/datasets/shashwatwork/fruitnet-indian-fruits-dataset-with-quality) |

## Results (test data)
- Quality model: 97.57% accuracy (Mixed precision 84%, the smallest class)
- Freshness model, first 6-class version: 99.48% accuracy

## Run
```
pip install -r requirements.txt
streamlit run fruit_app.py --theme.base light --theme.primaryColor "#7c3aed"
```

## Training (Google Colab, GPU)
`python train.py` and `python train_quality.py`

## Limitations
- Three fruits only; only the outer surface is judged.
- Dataset photos are clean and include similar or augmented images, so real-world accuracy can be lower.
