import streamlit as st
import numpy as np

st.set_page_config(page_title="NGO Impact Hub", layout="wide")
st.title("🤝 NGO Impact Hub")

causes = {
    'education': {'name': 'Education & Literacy', 'color': '🎓', 'urgency': 'High'},
    'healthcare': {'name': 'Healthcare Access', 'color': '🏥', 'urgency': 'Critical'},
    'environment': {'name': 'Environmental Conservation', 'color': '🌱', 'urgency': 'High'},
    'poverty': {'name': 'Poverty Alleviation', 'color': '💼', 'urgency': 'Critical'},
    'women': {'name': 'Women Empowerment', 'color': '👩', 'urgency': 'High'},
    'children': {'name': 'Child Welfare', 'color': '👧', 'urgency': 'Critical'}
}

opportunities = [
    {'id': 1, 'title': 'Math Tutor Needed', 'cause': 'education', 'hours': 10},
    {'id': 2, 'title': 'Medical Camp Volunteer', 'cause': 'healthcare', 'hours': 20},
    {'id': 3, 'title': 'Tree Planting Drive', 'cause': 'environment', 'hours': 5},
]

tab1, tab2 = st.tabs(["👥 Volunteer Matching", "💰 Donor Portal"])

with tab1:
    st.header("👥 Find Your Perfect Volunteer Opportunity")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Tell Us About Yourself")
        volunteer_name = st.text_input("Your Name")
        hours_available = st.slider("Hours Available Per Week", 0, 40, 10, 2)
        
        if st.button("🔍 Find Opportunities", use_container_width=True):
            if volunteer_name:
                st.markdown("---")
                st.subheader("🎯 Opportunities Matched For You")
                for i, opp in enumerate(opportunities[:3], 1):
                    cause = causes[opp['cause']]
                    st.write(f"### {i}. {opp['title']}")
                    st.write(f"**Cause:** {cause['color']} {cause['name']}")
                    st.write(f"**Hours:** {opp['hours']}/month")
                    st.write("---")

with tab2:
    st.header("💰 Support a Cause That Matters")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("👤 Tell Us About Your Giving")
        donor_name = st.text_input("Your Name", key="donor")
        donation_budget = st.slider("Donation Budget ($)", 100, 50000, 1000, 100)
        
        if st.button("💡 Get Recommendations", use_container_width=True):
            st.markdown("---")
            st.subheader("🎯 Recommended Causes")
            for cause_id, cause in list(causes.items())[:3]:
                st.write(f"### {cause['color']} {cause['name']}")
                st.write(f"**Urgency:** {cause['urgency']}")
                st.write("---")
