import streamlit as st
import requests
import re
import pandas as pd
from datetime import datetime
import json

# ==========================================
# 1. PAGE CONFIG & SESSION STATE
# ==========================================
st.set_page_config(page_title="Early-Exit Engine", page_icon="🚀", layout="wide")

# Persist chat history and analytics across reruns
if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# 2. SIDEBAR: SETTINGS & ANALYTICS
# ==========================================
with st.sidebar:
    st.header("⚙️ Engine Settings")
    budget = st.slider("Thinking Budget", min_value=5, max_value=200, value=15,
                       help="Max tokens the AI can spend thinking before forced exit.")
    
    st.divider()
    
    st.header("📈 Live Analytics")
    if st.session_state.history:
        # Create a dataframe from our history for the chart
        df = pd.DataFrame(st.session_state.history)
        
        st.markdown("**Latency Trend (Seconds)**")
        st.line_chart(df["latency_sec"], use_container_width=True, color="#ff4b4b")
        
        # Calculate Averages
        avg_lat = df["latency_sec"].mean()
        avg_thr = df["throughput"].mean()
        st.caption(f"**Avg Latency:** {avg_lat:.2f}s | **Avg Throughput:** {avg_thr:.0f} t/s")
        
        # Download History Button
        history_json = json.dumps(st.session_state.history, indent=2)
        st.download_button(
            label="💾 Download Session History",
            data=history_json,
            file_name=f"session_log_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No data yet. Send a prompt to generate metrics!")

# ==========================================
# 3. MAIN UI: HEADER
# ==========================================
st.title("🚀 Early-Exit AI Assistant")
st.markdown("Enterprise-grade inference dashboard demonstrating dynamic Chain-of-Thought truncation.")

# ==========================================
# 4. CHAT HISTORY DISPLAY (ChatGPT Style)
# ==========================================
for i, chat in enumerate(st.session_state.history):
    # User Bubble
    with st.chat_message("user", avatar="🧑‍💻"):
        st.write(chat["prompt"])
    
    # AI Bubble
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(chat["final_answer"])
        
        # Collapsible Metrics & Thoughts
        with st.expander(f"📊 Run Analytics & Internal Thoughts (Request #{i+1})"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Status", "🛑 Early Exit" if chat["is_early_exit"] else "🟢 Full Thought")
            m2.metric("Latency", f"{chat['latency_sec']:.2f} s")
            m3.metric("Throughput", f"{chat['throughput']:.0f} t/s", help="Tokens per second")
            m4.metric("Est. Tokens Saved", f"~{chat['saved_tokens']}", help="Estimated compute saved by truncating")
            
            st.divider()
            st.markdown("**🧠 Truncated Thought Process:**")
            st.caption(f"*{chat['thoughts']}*")

# ==========================================
# 5. INPUT & API PROCESSING
# ==========================================
# st.chat_input pins the text box to the bottom of the screen like ChatGPT
if prompt := st.chat_input("Ask a question or give a logic puzzle..."):
    
    # 1. Show user message instantly
    with st.chat_message("user", avatar="🧑‍💻"):
        st.write(prompt)
        
    # 2. Show AI thinking state
    with st.chat_message("assistant", avatar="🤖"):
        with st.status("Initializing Local GPU...", expanded=True) as status:
            st.write("Transmitting prompt to FastAPI Backend...")
            
            try:
                # 3. Call the API
                response = requests.post("http://localhost:8000/api/chat", json={
                    "prompt": prompt,
                    "max_think_tokens": budget,
                    "max_new_tokens": 500,
                    "max_answer_tokens": 200
                })
                response.raise_for_status()
                res = response.json()
                
                status.update(label="Response generated successfully!", state="complete", expanded=False)
                st.progress(100) # Visual progress bar completion
                
                # --- 4. ADVANCED PARSING & MATH ---
                raw_text = res['response']
                is_early_exit = res['status'] == "early_exit_triggered"
                latency_sec = res['latency_ms'] / 1000
                
                # 🛑 NEW FIX: Chop off the prompt and all tags before the AI's actual response
                # This removes "<｜User｜>what is java<｜Assistant｜>" completely
                clean_text = re.sub(r'^.*?<｜Assistant｜>', '', raw_text, flags=re.DOTALL)
                
                # Extract thoughts from the newly cleaned text
                think_match = re.search(r'<think>(.*?)</think>', clean_text, re.DOTALL)
                thoughts = think_match.group(1).strip() if think_match else "No thoughts detected."
                
                # Isolate the final answer by removing the entire thought block
                final_answer = clean_text
                if think_match:
                    final_answer = final_answer.replace(think_match.group(0), "") # Removes <think>...</think> perfectly
                
                # Final cleanup of any lingering closing tags or injected text
                final_answer = final_answer.replace("Final Answer:", "").replace("<｜end▁of▁sentence｜>", "").strip()
                
                # Calculate Throughput & Savings heuristics
                est_total_tokens = len(raw_text) / 4 
                throughput = est_total_tokens / latency_sec if latency_sec > 0 else 0
                saved_tokens = 150 if is_early_exit else 0

                
                # Calculate Throughput & Savings heuristics
                # (Assuming 1 token ≈ 4 characters for standard LLMs)
                est_total_tokens = len(raw_text) / 4 
                throughput = est_total_tokens / latency_sec if latency_sec > 0 else 0
                
                # If early exit triggered, we assume we saved roughly 150 tokens of rambling
                saved_tokens = 150 if is_early_exit else 0
                
                # --- 5. RENDER CURRENT RESPONSE ---
                st.markdown(final_answer)
                
                # --- 6. UPDATE SESSION STATE ---
                st.session_state.history.append({
                    "prompt": prompt,
                    "final_answer": final_answer,
                    "thoughts": thoughts,
                    "is_early_exit": is_early_exit,
                    "latency_sec": latency_sec,
                    "throughput": throughput,
                    "saved_tokens": saved_tokens
                })
                
                # Rerun to update the sidebar chart instantly
                st.rerun()

            except requests.exceptions.ConnectionError:
                status.update(label="Connection Failed", state="error")
                st.error("🚨 Could not connect to the API. Ensure FastAPI is running on port 8000.")
            except Exception as e:
                status.update(label="Engine Error", state="error")
                st.error(f"🚨 An error occurred: {e}")