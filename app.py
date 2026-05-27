import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Wine Classifier", layout="wide")
st.title("Определение типа вина (белое / красное)")

@st.cache_resource
def load_models():
    models = {}
    models_dir = 'models'
    
    with open(os.path.join(models_dir, 'logreg_clf.pkl'), 'rb') as f:
        models['Logistic Regression'] = pickle.load(f)
    with open(os.path.join(models_dir, 'knn_clf.pkl'), 'rb') as f:
        models['KNN (k=13)'] = pickle.load(f)
    with open(os.path.join(models_dir, 'nb_clf.pkl'), 'rb') as f:
        models['Naive Bayes'] = pickle.load(f)
    with open(os.path.join(models_dir, 'svm_clf.pkl'), 'rb') as f:
        models['SVM (RBF)'] = pickle.load(f)
    with open(os.path.join(models_dir, 'dt_clf.pkl'), 'rb') as f:
        models['Decision Tree'] = pickle.load(f)
    with open(os.path.join(models_dir, 'gb_clf.pkl'), 'rb') as f:
        models['Gradient Boosting'] = pickle.load(f)
    
    return models

@st.cache_resource
def load_scaler():
    with open(os.path.join('models', 'scaler_clf.pkl'), 'rb') as f:
        return pickle.load(f)

models = load_models()
scaler = load_scaler()

st.sidebar.title("Навигация")
page = st.sidebar.radio("Перейти к странице:", 
    ["О разработчике", "О датасете", "Визуализации", "Предсказание"])

if page == "О разработчике":
    st.header("О разработчике")
    col1, col2 = st.columns([1, 3])
    with col1:
        st.image("фото.jpg", caption="Фото студента", width=150)
    with col2:
        st.markdown("**ФИО:** [Шушакова Виктория Александровна]")
        st.markdown("**Группа:** [ФИТ-242]")
        st.markdown("**Тема:** Разработка Web-приложения для инференса моделей ML")
        st.markdown("**Задача:** Классификация типа вина (белое/красное) по химическим показателям")
        st.markdown("**Используемые технологии:** Python, Streamlit, scikit-learn, pandas, matplotlib, seaborn")

# ==================== СТРАНИЦА 2: О ДАТАСЕТЕ ====================
elif page == "О датасете":
    st.header("О наборе данных")
    st.markdown("""
    **Название:** Wine Quality Dataset
    
    **Источник:** UCI Machine Learning Repository
    
    **Описание:** Набор данных содержит химические показатели красных и белых вин. 
    Целевая переменная — тип вина (white / red).
    
    **Признаки (11):**
    - `fixed acidity` — фиксированная кислотность (г/дм³)
    - `volatile acidity` — летучая кислотность (г/дм³)
    - `citric acid` — лимонная кислота (г/дм³)
    - `residual sugar` — остаточный сахар (г/дм³)
    - `chlorides` — хлориды (г/дм³)
    - `free sulfur dioxide` — свободный диоксид серы (мг/дм³)
    - `total sulfur dioxide` — общий диоксид серы (мг/дм³)
    - `density` — плотность (г/см³)
    - `pH` — кислотность
    - `sulphates` — сульфаты (г/дм³)
    - `alcohol` — содержание алкоголя (% об.)
    
    **Целевая переменная:** `type` — тип вина (white / red)
    
    **Размер данных:** 5320 образцов
    """)
    
    # Загружаем и показываем данные
    df = pd.read_csv('winequality_clean.csv', sep=';')
    st.subheader("Первые 5 строк данных")
    st.dataframe(df.head())
    
    st.subheader("Базовая статистика")
    st.dataframe(df.describe())


elif page == "Визуализации":
    st.header("Визуализации зависимостей")
    
    df = pd.read_csv('winequality_clean.csv', sep=';')
    
    # График 1: Распределение алкоголя
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    sns.histplot(data=df, x='alcohol', hue='type', bins=30, alpha=0.6, ax=ax1)
    ax1.set_title('Распределение алкоголя по типам вина')
    ax1.set_xlabel('Алкоголь (% об.)')
    st.pyplot(fig1)
    
    # График 2: Boxplot летучей кислотности
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x='type', y='volatile acidity', ax=ax2)
    ax2.set_title('Летучая кислотность по типам вина')
    st.pyplot(fig2)
    
    # График 3: Scatter plot
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df, x='alcohol', y='density', hue='type', alpha=0.6, ax=ax3)
    ax3.set_title('Зависимость плотности от алкоголя')
    st.pyplot(fig3)
    
    # График 4: Корреляционная матрица
    fig4, ax4 = plt.subplots(figsize=(12, 10))
    corr = df.select_dtypes(include=['float64', 'int64']).corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax4)
    ax4.set_title('Корреляционная матрица признаков')
    st.pyplot(fig4)

else:
    st.header("Предсказание типа вина")
    
    # Выбор модели
    model_name = st.selectbox("Выберите модель", list(models.keys()))
    
    # Способ ввода
    input_method = st.radio("Способ ввода данных:", ["Ручной ввод", "Загрузить CSV файл"])
    
    if input_method == "Ручной ввод":
        col1, col2 = st.columns(2)
        
        with col1:
            fixed_acidity = st.number_input("fixed acidity (г/дм³)", 0.0, 20.0, 7.0)
            volatile_acidity = st.number_input("volatile acidity (г/дм³)", 0.0, 2.0, 0.3)
            citric_acid = st.number_input("citric acid (г/дм³)", 0.0, 2.0, 0.3)
            residual_sugar = st.number_input("residual sugar (г/дм³)", 0.0, 30.0, 2.0)
            chlorides = st.number_input("chlorides (г/дм³)", 0.0, 1.0, 0.05)
            free_sulfur_dioxide = st.number_input("free sulfur dioxide (мг/дм³)", 0, 300, 30)
        
        with col2:
            total_sulfur_dioxide = st.number_input("total sulfur dioxide (мг/дм³)", 0, 500, 100)
            density = st.number_input("density (г/см³)", 0.98, 1.1, 0.995)
            pH = st.number_input("pH", 2.0, 5.0, 3.2)
            sulphates = st.number_input("sulphates (г/дм³)", 0.0, 2.0, 0.5)
            alcohol = st.number_input("alcohol (% об.)", 5.0, 15.0, 10.0)
        
        input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                                chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
                                pH, sulphates, alcohol]])
        
        if st.button("Предсказать", type="primary"):
            # Масштабирование
            input_scaled = scaler.transform(input_data)
            
            # Предсказание
            pred = models[model_name].predict(input_scaled)[0]
            proba = models[model_name].predict_proba(input_scaled)[0]
            
            wine_type = "Красное вино" if pred == 1 else "Белое вино"
            confidence = proba[pred] * 100
            
            st.success(f"### {wine_type}")
            st.metric("Уверенность", f"{confidence:.2f}%")
            st.info(f"Вероятность быть белым: {proba[0]*100:.2f}% | Вероятность быть красным: {proba[1]*100:.2f}%")
    
    else:  # CSV загрузка
        uploaded_file = st.file_uploader("Выберите CSV файл", type=['csv'])
        
        if uploaded_file:
            df_input = pd.read_csv(uploaded_file)
            st.write("**Загруженные данные:**")
            st.dataframe(df_input.head())
            
            expected_cols = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
                            'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
                            'pH', 'sulphates', 'alcohol']
            
            if all(col in df_input.columns for col in expected_cols):
                if st.button("🔍 Предсказать всё", type="primary"):
                    X_input = df_input[expected_cols].values
                    X_scaled = scaler.transform(X_input)
                    
                    predictions = models[model_name].predict(X_scaled)
                    probabilities = models[model_name].predict_proba(X_scaled)
                    
                    df_input['predicted_type'] = ['red' if p == 1 else 'white' for p in predictions]
                    df_input['confidence_white'] = probabilities[:, 0]
                    df_input['confidence_red'] = probabilities[:, 1]
                    
                    st.write("**Результаты предсказания:**")
                    st.dataframe(df_input)
                    
                    # Кнопка скачивания
                    csv = df_input.to_csv(index=False).encode('utf-8')
                    st.download_button("Скачать результаты", csv, "predictions.csv", "text/csv")
            else:
                st.error(f"Файл должен содержать колонки: {expected_cols}")