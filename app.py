import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Business Popularity Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for minimalist design
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .prediction-card {
        background-color: #f8f9fa;
        border: 2px solid #1f77b4;
        border-radius: 10px;
        padding: 2rem;
        margin: 1rem 0;
        text-align: center;
    }
    
    .popular {
        color: #d62728;
        font-size: 1.5rem;
        font-weight: bold;
    }
    
    .not-popular {
        color: #2ca02c;
        font-size: 1.5rem;
        font-weight: bold;
    }
    
    .probability {
        font-size: 1.2rem;
        color: #1f77b4;
        margin-top: 1rem;
    }
    
    .sidebar .stSelectbox > div > div {
        background-color: #f0f8ff;
    }
    
    .sidebar .stSlider > div > div > div {
        background-color: #1f77b4;
    }
    
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        font-size: 1.1rem;
        font-weight: bold;
    }
    
    .stButton > button:hover {
        background-color: #0d5aa7;
    }
</style>
""", unsafe_allow_html=True)

# Load the trained model
@st.cache_data
def load_model():
    try:
        if not os.path.exists("hgb_final.pkl"):
            st.error("Файл модели 'hgb_final.pkl' не найден. Сначала запустите 'python train_model.py' для обучения модели.")
            return None
        model = joblib.load("hgb_final.pkl")
        return model
    except Exception as e:
        st.error(f"Ошибка загрузки модели: {str(e)}")
        return None


def prepare_input_data(user_inputs):
    """Prepare user inputs in the format expected by the model"""
    # Create a DataFrame with the user inputs
    data = {
        'review_count': user_inputs['review_count'],
        'price_num': user_inputs['price_num'],
        'has_delivery': 1 if user_inputs['has_delivery'] else 0,
        'has_pickup': 1 if user_inputs['has_pickup'] else 0,
        'has_reservation': 1 if user_inputs['has_reservation'] else 0,
        'is_closed': 1 if user_inputs['is_closed'] else 0,
        'log_review_count': np.log1p(user_inputs['review_count']),
        'lat_round': 40.7128,  # Default NYC coordinates
        'lon_round': -74.0060,
        'distance': 0.0  # Add missing distance feature
    }
    
    # Add category dummy variables (main_category_ prefix)
    categories = ['Restaurants', 'Food', 'Bars', 'Coffee & Tea', 'Fast Food',
                  'Pizza', 'Sandwiches', 'American (Traditional)', 'Mexican', 'Italian']
    for cat in categories:
        data[f'main_category_{cat}'] = 1 if user_inputs['main_category'] == cat else 0
    
    # Add city dummy variables (city_requested_ prefix)
    cities = ['New York', 'Los Angeles', 'San Francisco', 'Chicago', 'Houston']
    for city in cities:
        data[f'city_requested_{city}'] = 1 if user_inputs['city_requested'] == city else 0
    
    # Create DataFrame
    df = pd.DataFrame([data])
    
    # Получаем ожидаемые фичи из модели
    try:
        model = joblib.load("hgb_final.pkl")
        expected_features = model.feature_names_in_
        
        # Создаем DataFrame с правильными фичами
        final_data = {}
        for feature in expected_features:
            if feature in df.columns:
                final_data[feature] = df[feature].iloc[0]
            else:
                final_data[feature] = 0  # Значение по умолчанию для отсутствующих фичей
        
        return pd.DataFrame([final_data])
        
    except Exception as e:
        st.error(f"Ошибка при подготовке данных: {str(e)}")
        return df

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Прогноз Популярности Бизнеса</h1>', unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    if model is None:
        st.stop()
    
    # Create two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Характеристики Бизнеса")
        
        # Input controls
        user_inputs = {}
        
        # Review count
        user_inputs['review_count'] = st.slider(
            "Количество Отзывов",
            min_value=0,
            max_value=1000,
            value=50,
            help="Количество отзывов, которые получил бизнес"
        )
        
        # Price level
        price_options = {"$": 1, "$$": 2, "$$$": 3, "$$$$": 4}
        price_display = st.selectbox(
            "Ценовой Уровень",
            options=list(price_options.keys()),
            help="Ценовой диапазон бизнеса"
        )
        user_inputs['price_num'] = price_options[price_display]
        
        # Service options
        st.markdown("**Опции Обслуживания:**")
        user_inputs['has_delivery'] = st.checkbox("Есть Доставка", value=False)
        user_inputs['has_pickup'] = st.checkbox("Есть Самовывоз", value=False)
        user_inputs['has_reservation'] = st.checkbox("Есть Бронирование", value=False)
        
        # Business status
        user_inputs['is_closed'] = st.checkbox("Закрыт", value=False)
        
        # Main category
        categories = [
            'Restaurants', 'Food', 'Bars', 'Coffee & Tea', 'Fast Food',
            'Pizza', 'Sandwiches', 'American (Traditional)', 'Mexican', 'Italian'
        ]
        user_inputs['main_category'] = st.selectbox(
            "Основная Категория",
            options=categories,
            help="Основная категория бизнеса"
        )
        
        # City
        cities = ['New York', 'Los Angeles', 'San Francisco', 'Chicago', 'Houston']
        user_inputs['city_requested'] = st.selectbox(
            "Город",
            options=cities,
            help="Город, где находится бизнес"
        )
        
        # Predict button
        predict_button = st.button("🔮 Предсказать Популярность", type="primary")
    
    with col2:
        st.markdown("### Результат Прогноза")
        
        if predict_button:
            try:
                # Prepare input data
                input_data = prepare_input_data(user_inputs)
                
                # Make prediction
                prediction = model.predict(input_data)[0]
                probability = model.predict_proba(input_data)[0]
                
                # Display results
                st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                
                if prediction == 1:
                    st.markdown('<p class="popular">Популярный бизнес ✅</p>', unsafe_allow_html=True)
                else:
                    st.markdown('<p class="not-popular">Непопулярный бизнес ❌</p>', unsafe_allow_html=True)
                
                # Display probability
                success_prob = probability[1] * 100
                st.markdown(f'<p class="probability">Вероятность успеха: {success_prob:.1f}%</p>', unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Additional insights
                st.markdown("### Дополнительная Информация")
                if success_prob >= 80:
                    st.success("Высокая уверенность! Этот бизнес очень вероятно будет популярным.")
                elif success_prob >= 60:
                    st.info("Умеренная уверенность. У бизнеса хорошие шансы стать популярным.")
                elif success_prob >= 40:
                    st.warning("Низкая уверенность. Бизнес может быть популярным, но это неопределенно.")
                else:
                    st.error("Очень низкая уверенность. Бизнес вряд ли будет популярным.")
                
            except Exception as e:
                st.error(f"Ошибка при прогнозировании: {str(e)}")
        else:
            st.info("👈 Заполните характеристики бизнеса и нажмите 'Предсказать Популярность' для получения результата!")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Создано с помощью Streamlit • Powered by HistGradientBoostingClassifier"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
