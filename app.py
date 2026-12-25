"""Run with: streamlit run app.py"""
import streamlit as st
import torch
from dl_lab.generation import load_generator, generate

st.set_page_config(page_title="Character Text Generator",page_icon="✍️")
st.title("Character Text Generator")
st.write("Generate creative text with an LSTM trained on Shakespeare plays.")

@st.cache_resource
def load_model():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    return load_generator()

seed=st.text_input("Starting text",value="To be",max_chars=100)
temperature=st.slider("Temperature",min_value=.1,max_value=2.,value=.8,step=.1)
length=st.slider("New characters",min_value=20,max_value=1000,value=200,step=20)
if st.button("Generate text"):
    try:
        model,vocab=load_model()
        st.code(generate(model,vocab,seed,length,temperature),language=None)
    except (ValueError,FileNotFoundError) as exc:
        st.error(str(exc))
st.caption("Higher temperatures generally increase variation. Generated text may be incoherent.")
