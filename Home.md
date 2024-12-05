# Classificação Sentimental com Machine Learning

## **Definição do Problema**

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

### **Descrição do dataset**
- **Atributos principais:**
  - `nota`: Nota do produto (variável contínua).
  - `texto da avaliação`: Texto fornecido pelo cliente (variável categórica).
  - `compra verificada`: Indica se a compra foi legítima.
- **Transformações realizadas:**
  - Criação da variável `sentiment`:
    - `positive` para notas ≥ 4.
    - `negative` para notas ≤ 2.

---

## **Preparação de Dados**

### **Divisão entre treino e teste**
- **Treinamento:** 80% dos exemplos.
- **Teste:** 20% dos exemplos.

### **Uso de validação cruzada**
Sim, utilizamos validação cruzada com `GridSearchCV` para garantir avaliação robusta durante a otimização.

### **Transformações aplicadas**
1. **Vetorização de Texto:**
   - Representações numéricas com TF-IDF, considerando até 5000 palavras mais relevantes.
2. **Tratamento de Valores Ausentes:**
   - Linhas com textos ausentes ou sem notas foram removidas.

### **Refinamento de atributos**
- Apenas `texto da avaliação` foi usado como feature principal.
- Colunas adicionais como `compra verificada` podem ser exploradas futuramente.

---

## **Modelagem e Treinamento**

### **Algoritmos selecionados e justificativas**
1. **Regressão Logística:**
   - Escolhida pela simplicidade e interpretabilidade.
   - Fornece uma baseline robusta para problemas de classificação binária.
2. **Otimização de Hiperparâmetros:**
   - Usamos `GridSearchCV` para ajustar:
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
