# Classificação Sentimental com Machine Learning

Este projeto utiliza **Machine Learning** para realizar a **classificação sentimental** de avaliações de produtos. A seguir, detalhamos cada etapa da análise, desde o carregamento dos dados até o treinamento e avaliação do modelo.

## 1. Importação de Bibliotecas

Importamos as bibliotecas necessárias para manipulação de dados, visualização e modelagem.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.pipeline import Pipeline
import joblib
