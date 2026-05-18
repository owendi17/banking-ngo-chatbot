import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import spacy

st.set_page_config(page_title="Support Chatbot", layout="wide")

@st.cache_resource
def load_nlp():
    try:
        return spacy.load('en_core_web_sm')
    except:
        st.warning("spaCy model not loaded")
        return None

@st.cache_resource
def train_model():
    messages = [
        ("I was charged twice this month", "billing"),
        ("The API is not working", "technical_issue"),
        ("Can I add dark mode?", "feature_request"),
        ("How much is the Pro plan?", "general_inquiry"),
        ("I want to cancel", "cancel"),
        ("Can I upgrade to Pro?", "upgrade"),
        ("Your system is down", "technical_issue"),
        ("How do I export data?", "general_inquiry"),
        ("We need training", "feature_request"),
        ("We need more analytics", "upgrade"),
    ]
    
    for _ in range(5):
        for msg, intent in messages[:5]:
            messages.append((msg, intent))
    
    X_text = [m[0] for m in messages]
    y = [m[1] for m in messages]
    
    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    X_tfidf = tfidf.fit_transform(X_text)
    
    model = MultinomialNB()
    model.fit(X_tfidf, y)
    
    return model, tfidf

class OfflineSentimentAnalyzer:
    def __init__(self):
        self.positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
            'love', 'perfect', 'awesome', 'beautiful', 'brilliant', 'superb'
        }
        self.negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'poor', 'hate', 'worst',
            'broken', 'error', 'failed', 'issue', 'problem', 'upset', 'angry'
        }
    
    def polarity_scores(self, text):
        words = text.lower().split()
        pos = sum(1 for w in words if w.strip('.,!?') in self.positive_words)
        neg = sum(1 for w in words if w.strip('.,!?') in self.negative_words)
        total = pos + neg
        
        if total == 0:
            compound = 0
        else:
            compound = (pos - neg) / total
        
        return {
            'compound': compound,
            'pos': pos / max(len(words), 1),
            'neg': neg / max(len(words), 1)
        }

model, tfidf = train_model()
sentiment_analyzer = OfflineSentimentAnalyzer()
nlp = load_nlp()

products = {
    'basic_plan': {'name': 'Basic Plan', 'price': 9.99},
    'pro_plan': {'name': 'Pro Plan', 'price': 29.99},
    'premium_plan': {'name': 'Premium Plan', 'price': 99.99},
    'training': {'name': 'Training Program', 'price': 499.99},
    'consulting': {'name': 'Consulting Package', 'price': 249.99},
}

st.title("🤖 Customer Support Chatbot")
st.markdown("Powered by NLP & Machine Learning")
st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Enter Your Message")
    customer_message = st.text_area(
        "What's your issue?",
        placeholder="E.g., 'I was charged twice this month!'",
        height=100
    )
    
    if st.button("🔍 Analyze", use_container_width=True):
        if customer_message:
            X_tfidf = tfidf.transform([customer_message])
            intent = model.predict(X_tfidf)[0]
            confidence = np.max(model.predict_proba(X_tfidf)[0])
            
            sentiment_scores = sentiment_analyzer.polarity_scores(customer_message)
            sentiment = sentiment_scores['compound']
            
            urgency_keywords = {'urgent', 'asap', 'immediately', 'critical', 'now'}
            urgency = any(word in customer_message.lower() for word in urgency_keywords)
            
            st.markdown("---")
            
            st.subheader("🎯 Results")
            col_intent, col_conf = st.columns(2)
            with col_intent:
                st.metric("Intent", intent.upper())
            with col_conf:
                st.metric("Confidence", f"{confidence:.0%}")
            
            sentiment_label = "😊 Positive" if sentiment > 0.3 else "😔 Negative" if sentiment < -0.3 else "😐 Neutral"
            col_sent, col_score = st.columns(2)
            with col_sent:
                st.metric("Sentiment", sentiment_label)
            with col_score:
                st.metric("Score", f"{sentiment:.2f}")
            
            priority = "🔴 CRITICAL" if urgency else "🟢 NORMAL"
            st.metric("Priority", priority)
            
            st.markdown("---")
            st.subheader("📋 Recommendations")
            
            solutions = {
                'billing': ['Check invoice', 'Review transactions', 'Process refund'],
                'technical_issue': ['Check docs', 'Run diagnostic', 'Contact support'],
                'feature_request': ['View roadmap', 'Vote on feature', 'Schedule demo'],
                'cancel': ['Discuss issues', 'Offer discount', 'Propose alternative'],
                'upgrade': ['Compare plans', 'Show ROI', 'Schedule demo'],
                'general_inquiry': ['Provide docs', 'Send resources', 'Schedule call'],
            }
            
            st.write("**Solutions:**")
            for i, solution in enumerate(solutions.get(intent, [])[:3], 1):
                st.write(f"{i}. {solution}")
            
            recommended_products = {
                'billing': ['pro_plan', 'premium_plan'],
                'technical_issue': ['training'],
                'feature_request': ['pro_plan', 'consulting'],
                'cancel': ['pro_plan'],
                'upgrade': ['premium_plan', 'training'],
                'general_inquiry': ['basic_plan', 'pro_plan'],
            }
            
            st.write("**Products:**")
            for product_id in recommended_products.get(intent, [])[:2]:
                if product_id in products:
                    prod = products[product_id]
                    st.write(f"- {prod['name']}: ${prod['price']:.2f}")

with col2:
    st.subheader("📊 Examples")
    examples = [
        "I was charged twice!",
        "System is down!",
        "Great product!",
        "I want to upgrade",
        "I want to cancel"
    ]
    
    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state.example = example

st.markdown("---")
st.markdown("✨ Built with Streamlit | NLP Powered")
