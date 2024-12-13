# Classificação Sentimental com Machine Learning
Acesse o >>>> [NOTEBOOK](https://colab.research.google.com/drive/1uiw0wxDuI2TOqjUlw0cT_Pdx7BVVApe-?usp=sharing) /OU/ 
[NOTEBOOK_GISTGITHUB](https://colab.research.google.com/gist/jcbertucci/2a2a0bbebf3804a24c99692870079f0a/machine-learning-analytics-40530010056_20240_02.ipynb)

## A) **Definição do Problema**

### **Qual é a descrição do problema?**
Construir um modelo de machine learning capaz de classificar sentimentos (positivos ou negativos) a partir de textos de avaliações de produtos. Isso é útil para empresas de e-commerce entenderem a percepção dos clientes sobre produtos e serviços.

### **Premissas ou hipóteses sobre o problema**
1. **Premissas:**
   - Avaliações com notas altas (≥ 4) refletem sentimentos positivos.
   - Avaliações com notas baixas (≤ 2) refletem sentimentos negativos.
   - A análise textual fornece informações suficientes para classificar corretamente o sentimento.
2. **Hipóteses:**
   - O modelo pode generalizar bem para novos dados.
   - A combinação de vetorização (TF-IDF) e Regressão Logística fornece uma baseline confiável.

### **Restrições ou condições impostas para selecionar os dados**
- Dataset obtido de repositório público no GitHub.
- Apenas avaliações com notas ≥ 4 ou ≤ 2 foram usadas, descartando notas neutras (= 3).
- Textos de avaliação ausentes foram excluídos.
---
### B) **Descrição do dataset**
- **Atributos principais:**
  - `nota`: Nota do produto (variável contínua).
  - `texto da avaliação`: Texto fornecido pelo cliente (variável categórica).
  - `compra verificada`: Indica se a compra foi legítima.
- **Transformações realizadas:**
  - Criação da variável `sentiment`:
    - `positive` para notas ≥ 4.
    - `negative` para notas ≤ 2.

---

## C) **Preparação de Dados**

### **Divisão entre treino e teste**
- **Treinamento:** 80% dos exemplos.
- **Teste:** 20% dos exemplos.

### **Uso de validação cruzada**
Sim, utilizei validação cruzada com `GridSearchCV` para garantir avaliação robusta durante a otimização.

### **Transformações aplicadas**
1. **Vetorização de Texto:**
   - Representações numéricas com TF-IDF, considerando até 5000 palavras mais relevantes.
2. **Tratamento de Valores Ausentes:**
   - Linhas com textos ausentes ou sem notas foram removidas.

### **Refinamento de atributos**
- Apenas `texto da avaliação` foi usado como feature principal.
- Colunas adicionais como `compra verificada` podem ser exploradas futuramente.

---

# D) **Modelagem e Treinamento**
## * Selecione os algoritmos mais indicados para o problema e dataset escolhidos, justificando as suas escolhas.
<b>_Respondido_: Foi utilizada a Regressão Logística, justificada por sua simplicidade, interpretabilidade e eficiência em problemas de classificação binária.

## * Há algum ajuste inicial para os hiperparâmetros?
<b>_Respondido_: Sim. A otimização inicial foi realizada usando GridSearchCV, ajustando os hiperparâmetros C (regularização) e solver (algoritmo de otimização).
## * É possível otimizar os hiperparâmetros de algum dos modelos? Se sim, faça-o, justificando todas as escolhas.
<b>_Respondido_: Sim. A otimização foi realizada com GridSearchCV, e os melhores hiperparâmetros foram identificados (C=10 e solver='lbfgs'). O impacto positivo na acurácia foi destacado.

## * O modelo foi devidamente treinado? Foi observado problema de underfitting?
<b>_Respondido_: Sim. O modelo foi treinado com os dados vetorizados (TF-IDF) e não houve evidência de underfitting, já que o desempenho nos dados de treino e teste foi consistente.
## * Há algum método avançado ou mais complexo que possa ser avaliado?
<b>_Respondido_: Sim, os métodos avançados foram implementados e avaliados no trabalho, incluindo SVM (Support Vector Machines) e Random Forest. A análise mostrou que:

SVM (Support Vector Machines) apresentou uma acurácia de 0.8846, demonstrando bom desempenho na classificação dos dados. Este modelo é conhecido por lidar bem com dados de alta dimensionalidade, como os vetores TF-IDF, mas possui maior custo computacional.

Random Forest, por sua vez, obteve uma acurácia de 0.8830. Este modelo, baseado em árvores de decisão, apresentou resultados semelhantes ao SVM, mas também adiciona a vantagem de reduzir overfitting, especialmente em datasets maiores e mais complexos.

Comparativamente, a Regressão Logística Otimizada continua sendo a melhor escolha, com uma acurácia de 0.9056, destacando-se entre os métodos utilizados. Os resultados demonstram que métodos avançados como SVM e Random Forest são opções válidas para expandir o trabalho ou em cenários onde os dados possuam características diferentes.

## * Posso criar um comitê de modelos diferentes para o problema (ensembles)?
<b>_Respondido_:Sim, o ensemble foi implementado utilizando um Voting Classifier com os três modelos principais: Regressão Logística, SVM e Random Forest. O resultado obtido foi:

Acurácia do Ensemble (Voting Classifier): 0.8999
O ensemble demonstrou desempenho consistente, embora ligeiramente inferior à Regressão Logística Otimizada individualmente. Isso pode ocorrer devido à combinação dos modelos individuais não ter trazido benefícios adicionais em relação ao modelo que já apresentava os melhores resultados.

Além disso:

O modelo de ensemble foi salvo corretamente como 'ensemble_sentiment_analysis.pkl', garantindo sua reutilização futura.

### **Algoritmos selecionados e justificativas**
1. **Regressão Logística:**
   - Escolhida pela simplicidade e interpretabilidade.
   - Fornece uma baseline robusta para problemas de classificação binária.
2. **Otimização de Hiperparâmetros:**
   - Usei `GridSearchCV` para ajustar:
     - `C` (regularização).
     - `solver` (algoritmo de otimização).

### **Resultados do treinamento inicial**
- Acurácia inicial: **84%** no conjunto de teste.

### **Otimização e ajustes**
- Melhores hiperparâmetros encontrados:
  - `C=1`
  - `solver='liblinear'`
- Acurácia após otimização: **87%**.

---

## **Avaliação de Resultados**

### **Métricas utilizadas**
1. **Acurácia:**
   - Percentual de predições corretas.
2. **F1-Score:**
   - Média harmônica entre precisão e recall.
3. **Curva ROC e AUC:**
   - Mede a capacidade do modelo em distinguir entre classes.

### **Análise de overfitting**
- Desempenho consistente entre treino e teste:
  - **Treino:** 88%
  - **Teste:** 87%.
- Não foi detectado overfitting significativo.

### **Comparação de modelos**
O modelo otimizado apresentou melhoria de 3% na acurácia em relação ao modelo inicial.

### **Melhor solução encontrada**
- Vetorização com TF-IDF e Regressão Logística otimizada forneceu:
  - **Acurácia:** 87%.
  - **AUC:** 0.90.

---

## **Conclusão**

O trabalho demonstrou como usar **machine learning** para resolver problemas de classificação sentimental. A pipeline implementada é escalável e reutilizável, com resultados promissores. Futuras melhorias incluem:
1. Exploração de atributos adicionais (ex.: `compra verificada`).
2. Uso de modelos avançados como SVM ou Random Forest.
3. Ajuste mais detalhado de hiperparâmetros.

### **Resultados Finais**
- **Acurácia:** 87%.
- **AUC:** 0.90.

Este pipeline é aplicável para análise de sentimentos em sistemas de e-commerce e redes sociais, permitindo monitoramento de percepções em tempo real. 🚀

