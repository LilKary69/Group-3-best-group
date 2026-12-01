import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.title("My first dashboard")

# Widgets: each one returns the value the user picks
n = st.slider("Number of patients", 50, 1000, 300)
mean_age = st.slider("Average age", 30, 70, 50)

# Dummy data that depends on the slider values
rng = np.random.default_rng(42)
age = rng.normal(mean_age, 10, n)
blood_pressure = 90 + 0.8 * age + rng.normal(0, 12, n)
df = pd.DataFrame({"age": age, "blood_pressure": blood_pressure})

# Graph 1: histogram (matplotlib)
fig, ax = plt.subplots()
ax.hist(df["age"], bins=20, color="teal")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Number of patients")
st.pyplot(fig)
plt.close(fig)  # free memory

# Graph 2: scatter plot (built into Streamlit)
st.scatter_chart(df, x="age", y="blood_pressure")
