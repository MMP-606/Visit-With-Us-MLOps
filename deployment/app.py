import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
st.set_page_config(page_title='Visit with Us | Wellness Tourism',page_icon='🌿')
st.title('Wellness Tourism Package — Purchase Prediction')
st.write('Enter customer details to estimate purchase likelihood.')
MODEL_PATH = Path(__file__).parent/'wellness_purchase_model.joblib'
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists(): st.error('Model missing. Run the GitHub Actions training workflow first.'); st.stop()
    return joblib.load(MODEL_PATH)
model = load_model()
with st.form('customer_details'):
    c1,c2 = st.columns(2)
    with c1:
        age=st.number_input('Age',18,100,35); contact=st.selectbox('Type of Contact',['Self Enquiry','Company Invited'])
        city=st.selectbox('City Tier',[1,2,3]); duration=st.number_input('Duration of Pitch',min_value=0.0,value=10.0)
        occupation=st.selectbox('Occupation',['Salaried','Small Business','Large Business','Free Lancer']); gender=st.selectbox('Gender',['Male','Female','Fe Male'])
        visitors=st.number_input('Number of People Visiting',1,20,2); followups=st.number_input('Number of Follow-ups',0,20,3)
        product=st.selectbox('Product Pitched',['Basic','Standard','Deluxe','Super Deluxe','King'])
    with c2:
        stars=st.selectbox('Preferred Property Star',[3,4,5]); marital=st.selectbox('Marital Status',['Single','Married','Divorced','Unmarried'])
        trips=st.number_input('Number of Trips',0.0,30.0,3.0); passport=st.selectbox('Passport',[0,1])
        satisfaction=st.selectbox('Pitch Satisfaction Score',[1,2,3,4,5]); own_car=st.selectbox('Own Car',[0,1])
        children=st.number_input('Number of Children Visiting',0,10,0); designation=st.selectbox('Designation',['Executive','Manager','Senior Manager','AVP','VP'])
        income=st.number_input('Monthly Income',min_value=0.0,value=30000.0,step=1000.0)
    submitted=st.form_submit_button('Predict')
if submitted:
    row=pd.DataFrame([{'Age':age,'TypeofContact':contact,'CityTier':city,'DurationOfPitch':duration,'Occupation':occupation,'Gender':gender,'NumberOfPersonVisiting':visitors,'NumberOfFollowups':followups,'ProductPitched':product,'PreferredPropertyStar':stars,'MaritalStatus':marital,'NumberOfTrips':trips,'Passport':passport,'PitchSatisfactionScore':satisfaction,'OwnCar':own_car,'NumberOfChildrenVisiting':children,'Designation':designation,'MonthlyIncome':income}])
    pred=int(model.predict(row)[0]); probability=float(model.predict_proba(row)[0,1])
    st.metric('Estimated purchase probability',f'{probability:.1%}')
    st.success('Likely to purchase. Consider prioritizing this customer.') if pred==1 else st.info('Less likely to purchase. Consider a different engagement strategy.')
    st.caption('Decision-support estimate only; not a guarantee of purchase.')
