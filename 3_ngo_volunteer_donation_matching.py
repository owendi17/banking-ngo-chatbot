"""
NGO/SOCIAL IMPACT PROJECT: Volunteer Matching + Donation Recommendation System
================================================================================
Dataset: NGO volunteer profiles, cause descriptions, donor interests
NLP Component: Profile analysis, cause matching, impact sentiment
Recommendation: Match volunteers to opportunities, donations to causes
Production-Ready: YES
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, ndcg_score
import spacy
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Download NLTK resources
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

# Load spaCy
try:
    nlp = spacy.load('en_core_web_sm')
except:
    print("Download spacy model: python -m spacy download en_core_web_sm")

class NGOImpactMatchingSystem:
    """
    Integrated system for:
    1. Matching volunteers to opportunities based on skills/interests
    2. Analyzing donor profiles and recommending causes
    3. Measuring impact and social return on investment
    """
    
    def __init__(self):
        self.volunteer_tfidf = TfidfVectorizer(max_features=50, stop_words='english')
        self.opportunity_tfidf = TfidfVectorizer(max_features=50, stop_words='english')
        self.donor_matcher = None
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        self.impact_model = None
        self.scaler = StandardScaler()
        self.causes = self._load_causes()
        self.skill_matrix = self._load_skill_matrix()
        
    def _load_causes(self):
        """Load NGO causes/programs database"""
        causes = {
            'education': {
                'name': 'Education & Literacy',
                'description': 'Programs for student tutoring, adult literacy, and educational support',
                'impact_metrics': ['students_helped', 'literacy_rate'],
                'urgency': 'high',
                'funding_needed': 50000,
                'matching_keywords': ['teach', 'tutor', 'education', 'school', 'literacy', 'student']
            },
            'healthcare': {
                'name': 'Healthcare Access',
                'description': 'Medical camps, health awareness, and healthcare accessibility',
                'impact_metrics': ['lives_improved', 'people_screened'],
                'urgency': 'critical',
                'funding_needed': 100000,
                'matching_keywords': ['health', 'medical', 'doctor', 'nurse', 'disease', 'wellness']
            },
            'environment': {
                'name': 'Environmental Conservation',
                'description': 'Tree planting, recycling, and environmental protection initiatives',
                'impact_metrics': ['trees_planted', 'waste_diverted'],
                'urgency': 'high',
                'funding_needed': 30000,
                'matching_keywords': ['environment', 'plant', 'green', 'recycle', 'conservation', 'climate']
            },
            'poverty': {
                'name': 'Poverty Alleviation',
                'description': 'Skill training, microfinance, and livelihood programs',
                'impact_metrics': ['people_lifted', 'income_increased'],
                'urgency': 'critical',
                'funding_needed': 75000,
                'matching_keywords': ['poverty', 'skill', 'livelihood', 'training', 'income', 'employment']
            },
            'women_empowerment': {
                'name': 'Women Empowerment',
                'description': 'Gender equality, safety, and economic independence programs',
                'impact_metrics': ['women_empowered', 'safety_improved'],
                'urgency': 'high',
                'funding_needed': 60000,
                'matching_keywords': ['women', 'gender', 'equality', 'safety', 'empowerment', 'rights']
            },
            'child_welfare': {
                'name': 'Child Welfare',
                'description': 'Child protection, welfare, and development programs',
                'impact_metrics': ['children_helped', 'protection_cases'],
                'urgency': 'critical',
                'funding_needed': 80000,
                'matching_keywords': ['child', 'kid', 'welfare', 'protection', 'development', 'minor']
            }
        }
        return causes
    
    def _load_skill_matrix(self):
        """Load volunteer skill categories"""
        return {
            'teaching': ['tutor', 'teach', 'education', 'coaching', 'mentoring'],
            'healthcare': ['doctor', 'nurse', 'medical', 'counseling', 'health'],
            'technical': ['coding', 'it', 'programming', 'tech', 'software', 'website'],
            'logistics': ['coordination', 'planning', 'management', 'organization'],
            'fundraising': ['fundraise', 'donation', 'marketing', 'communication'],
            'manual_labor': ['construction', 'planting', 'cleaning', 'physical'],
            'administration': ['admin', 'office', 'data', 'analysis', 'reporting'],
            'creative': ['design', 'art', 'writing', 'content', 'media']
        }
    
    def create_sample_volunteer_data(self, n_volunteers=100):
        """Create realistic volunteer profiles"""
        skills = list(self.skill_matrix.keys())
        
        volunteer_data = []
        for i in range(n_volunteers):
            primary_skill = np.random.choice(skills)
            secondary_skill = np.random.choice(skills)
            
            volunteer_profile = (
                f"I have experience in {primary_skill}. "
                f"Also skilled at {secondary_skill}. "
                f"Available {np.random.randint(2, 20)} hours per week. "
            )
            
            if np.random.rand() > 0.5:
                volunteer_profile += "Very passionate about education and helping underprivileged students. "
            if np.random.rand() > 0.6:
                volunteer_profile += "Interested in environmental conservation and sustainability. "
            
            volunteer_data.append({
                'volunteer_id': f'VOL_{i:04d}',
                'name': f'Volunteer_{i}',
                'profile': volunteer_profile,
                'primary_skill': primary_skill,
                'hours_available': np.random.randint(2, 20),
                'experience_years': np.random.randint(0, 15),
                'certifications': np.random.choice([0, 1, 2], 1)[0],
                'joined_date': datetime.now() - timedelta(days=np.random.randint(30, 1000))
            })
        
        return pd.DataFrame(volunteer_data)
    
    def create_sample_opportunity_data(self, n_opportunities=30):
        """Create volunteer opportunity listings"""
        opportunity_data = []
        
        for i, cause_id in enumerate(list(self.causes.keys()) * 5):
            cause = self.causes[cause_id]
            
            opportunity = (
                f"Help with {cause['name']}. "
                f"We need volunteers with skills in {', '.join(np.random.choice(list(self.skill_matrix.keys()), 2, replace=False))}. "
                f"This is a {np.random.choice(['one-time', 'ongoing', 'seasonal'])} opportunity. "
                f"Impact: {np.random.choice(cause['impact_metrics'])} "
            )
            
            opportunity_data.append({
                'opportunity_id': f'OPP_{i:04d}',
                'cause_id': cause_id,
                'cause_name': cause['name'],
                'description': opportunity,
                'required_skills': np.random.choice(list(self.skill_matrix.keys()), 
                                                   np.random.randint(1, 4), replace=False).tolist(),
                'hours_needed': np.random.randint(10, 100),
                'urgency': cause['urgency'],
                'posted_date': datetime.now() - timedelta(days=np.random.randint(1, 90)),
                'expected_impact': np.random.randint(10, 500),
                'difficulty': np.random.choice(['easy', 'moderate', 'challenging'])
            })
        
        return pd.DataFrame(opportunity_data)
    
    def extract_volunteer_features(self, profiles):
        """Extract NLP and structured features from volunteer profiles"""
        features = []
        
        for profile in profiles:
            doc = nlp(profile.lower())
            
            # Skill matching
            skill_match = {}
            for skill_type, keywords in self.skill_matrix.items():
                match_count = sum(1 for keyword in keywords if keyword in profile.lower())
                skill_match[skill_type] = match_count
            
            # Sentiment and enthusiasm
            vader_scores = self.sentiment_analyzer.polarity_scores(profile)
            
            # Experience indicators
            exp_keywords = ['year', 'experience', 'expert', 'advanced', 'professional']
            exp_count = sum(1 for keyword in exp_keywords if keyword in profile.lower())
            
            # Passion indicators
            passion_keywords = ['passionate', 'love', 'excited', 'interested', 'committed']
            passion_count = sum(1 for keyword in passion_keywords if keyword in profile.lower())
            
            feature_dict = {
                'text_sentiment': vader_scores['compound'],
                'text_enthusiasm': passion_count,
                'text_experience': exp_count,
                'profile_length': len(doc)
            }
            
            # Add skill matches
            for skill_type, count in skill_match.items():
                feature_dict[f'skill_{skill_type}'] = count
            
            features.append(feature_dict)
        
        return pd.DataFrame(features).fillna(0)
    
    def match_volunteers_to_opportunities(self, volunteer_df, opportunity_df):
        """
        Content-based recommendation: match volunteers to opportunities
        Uses TF-IDF similarity between volunteer profiles and opportunity descriptions
        """
        print("\n" + "="*60)
        print("VOLUNTEER-OPPORTUNITY MATCHING")
        print("="*60)
        
        # Combine all text
        all_profiles = list(volunteer_df['profile'].values) + list(opportunity_df['description'].values)
        
        # Vectorize
        tfidf = TfidfVectorizer(max_features=100, stop_words='english')
        tfidf_matrix = tfidf.fit_transform(all_profiles)
        
        # Split into volunteer and opportunity vectors
        volunteer_vectors = tfidf_matrix[:len(volunteer_df)]
        opportunity_vectors = tfidf_matrix[len(volunteer_df):]
        
        # Compute similarity
        similarity_matrix = cosine_similarity(volunteer_vectors, opportunity_vectors)
        
        # Create recommendations
        recommendations = []
        
        for vol_idx, volunteer in volunteer_df.iterrows():
            # Get top opportunities
            top_opp_indices = np.argsort(similarity_matrix[vol_idx])[::-1][:5]
            
            for rank, opp_idx in enumerate(top_opp_indices, 1):
                opportunity = opportunity_df.iloc[opp_idx]
                similarity_score = similarity_matrix[vol_idx][opp_idx]
                
                # Skill compatibility
                skill_match = sum(1 for skill in opportunity['required_skills'] 
                                if skill == volunteer['primary_skill'])
                
                # Feasibility (hours available vs needed)
                feasibility = min(volunteer['hours_available'] / max(opportunity['hours_needed'] / 10, 1), 1.0)
                
                # Overall score
                overall_score = (similarity_score * 0.5 + 
                               skill_match * 0.2 + 
                               feasibility * 0.3)
                
                recommendations.append({
                    'volunteer_id': volunteer['volunteer_id'],
                    'volunteer_name': volunteer['name'],
                    'opportunity_id': opportunity['opportunity_id'],
                    'cause': opportunity['cause_name'],
                    'description': opportunity['description'],
                    'match_score': overall_score,
                    'text_similarity': similarity_score,
                    'skill_compatibility': skill_match,
                    'feasibility_score': feasibility,
                    'rank': rank
                })
        
        return pd.DataFrame(recommendations)
    
    def create_sample_donor_data(self, n_donors=50):
        """Create donor profiles"""
        donor_data = []
        
        for i in range(n_donors):
            interests = np.random.choice(list(self.causes.keys()), 
                                        np.random.randint(1, 3), replace=False).tolist()
            
            donor_profile = (
                f"Interested in supporting {', '.join([self.causes[c]['name'] for c in interests])}. "
                f"Budget: ${np.random.choice([1000, 5000, 10000, 25000, 50000])}. "
            )
            
            if np.random.rand() > 0.5:
                donor_profile += "Looking for high-impact, measurable outcomes. "
            if np.random.rand() > 0.6:
                donor_profile += "Prefer causes focused on empowerment and sustainability. "
            
            donor_data.append({
                'donor_id': f'DON_{i:04d}',
                'interests': interests,
                'budget': np.random.choice([1000, 5000, 10000, 25000, 50000]),
                'profile': donor_profile,
                'impact_focus': np.random.choice(['quantity', 'sustainability', 'innovation']),
                'donated_before': np.random.choice([True, False])
            })
        
        return pd.DataFrame(donor_data)
    
    def recommend_causes_for_donor(self, donor_profile, donor_budget, impact_focus):
        """Recommend causes/NGOs for donors"""
        recommendations = []
        
        for cause_id, cause in self.causes.items():
            # Budget match
            if donor_budget < cause['funding_needed'] * 0.1:
                continue  # Too expensive
            
            # Impact alignment
            impact_score = 0.7  # Base score
            
            if impact_focus == 'sustainability' and cause['urgency'] == 'critical':
                impact_score += 0.1
            elif impact_focus == 'innovation':
                impact_score += 0.05
            
            # Keyword matching
            keywords = cause['matching_keywords']
            keyword_matches = sum(1 for keyword in keywords if keyword in donor_profile.lower())
            text_similarity = keyword_matches / len(keywords)
            
            # Funding leverage (how much impact per dollar)
            leverage = cause['funding_needed'] / max(donor_budget, 1)
            impact_per_dollar = min(leverage, 1.0)
            
            overall_score = (text_similarity * 0.4 + 
                           impact_score * 0.3 + 
                           impact_per_dollar * 0.3)
            
            recommendations.append({
                'cause_id': cause_id,
                'cause_name': cause['name'],
                'description': cause['description'],
                'funding_needed': cause['funding_needed'],
                'donor_can_contribute': min(donor_budget, cause['funding_needed']),
                'urgency': cause['urgency'],
                'match_score': overall_score,
                'recommended_amount': min(donor_budget, cause['funding_needed'])
            })
        
        # Sort by match score
        recommendations = sorted(recommendations, 
                                key=lambda x: x['match_score'], 
                                reverse=True)
        
        return recommendations
    
    def calculate_impact_metrics(self, donation_amount, cause_id):
        """Calculate expected impact of a donation"""
        cause = self.causes[cause_id]
        
        # Impact calculation (simplified)
        base_impact = {
            'education': 5,  # students per $1000
            'healthcare': 3,  # lives improved per $1000
            'environment': 50,  # trees per $1000
            'poverty': 2,  # people lifted per $1000
            'women_empowerment': 4,  # women per $1000
            'child_welfare': 3  # children per $1000
        }
        
        multiplier = base_impact.get(cause_id, 1)
        expected_impact = (donation_amount / 1000) * multiplier
        roi = expected_impact / donation_amount * 100  # Impact per dollar
        
        return {
            'expected_direct_impact': int(expected_impact),
            'roi_per_dollar': roi,
            'impact_metric': cause['impact_metrics'][0]
        }


# MAIN EXECUTION
if __name__ == "__main__":
    print("\n" + "="*60)
    print("NGO/SOCIAL IMPACT: VOLUNTEER & DONATION MATCHING SYSTEM")
    print("="*60)
    
    # Initialize system
    system = NGOImpactMatchingSystem()
    
    # Load data
    print("\nPreparing volunteer and opportunity data...")
    volunteers = system.create_sample_volunteer_data(n_volunteers=50)
    opportunities = system.create_sample_opportunity_data(n_opportunities=20)
    donors = system.create_sample_donor_data(n_donors=30)
    
    print(f"✓ Loaded {len(volunteers)} volunteers")
    print(f"✓ Loaded {len(opportunities)} opportunities")
    print(f"✓ Loaded {len(donors)} donors")
    
    # Match volunteers to opportunities
    matches = system.match_volunteers_to_opportunities(volunteers, opportunities)
    
    print("\n" + "="*60)
    print("TOP VOLUNTEER MATCHES")
    print("="*60)
    
    # Show top matches for each volunteer
    for volunteer_id in volunteers['volunteer_id'].head(3):
        vol = volunteers[volunteers['volunteer_id'] == volunteer_id].iloc[0]
        vol_matches = matches[matches['volunteer_id'] == volunteer_id].head(2)
        
        print(f"\n{'─'*60}")
        print(f"Volunteer: {vol['name']} ({volunteer_id})")
        print(f"Skills: {vol['primary_skill']}")
        print(f"Hours Available: {vol['hours_available']}/week")
        print(f"\nTop Opportunities:")
        
        for _, match in vol_matches.iterrows():
            print(f"  {match['opportunity_id']} - {match['cause']}")
            print(f"  Match Score: {match['match_score']:.0%}")
            print(f"  Skill Compatibility: {match['skill_compatibility']}/1")
            print(f"  Feasibility: {match['feasibility_score']:.0%}")
    
    # Donor recommendations
    print("\n" + "="*60)
    print("DONOR RECOMMENDATIONS")
    print("="*60)
    
    for _, donor in donors.head(3).iterrows():
        donor_recs = system.recommend_causes_for_donor(
            donor['profile'],
            donor['budget'],
            donor['impact_focus']
        )
        
        print(f"\n{'─'*60}")
        print(f"Donor: {donor['donor_id']}")
        print(f"Budget: ${donor['budget']:,}")
        print(f"Impact Focus: {donor['impact_focus']}")
        print(f"\nTop Recommended Causes:")
        
        for i, rec in enumerate(donor_recs[:2], 1):
            impact = system.calculate_impact_metrics(rec['recommended_amount'], rec['cause_id'])
            
            print(f"  {i}. {rec['cause_name']}")
            print(f"     Match Score: {rec['match_score']:.0%}")
            print(f"     Recommended Donation: ${rec['recommended_amount']:,}")
            print(f"     Expected Impact: {impact['expected_direct_impact']} {impact['impact_metric']}")
            print(f"     ROI: {impact['roi_per_dollar']:.2f} units/$")
            print(f"     Urgency: {rec['urgency']}")
    
    print("\n✓ NGO/Social Impact project complete!")
