import streamlit as st
import pandas as pd
import os
import tempfile
from langchain_openai import OpenAI
from langchain_experimental.agents import create_csv_agent
import streamlit.components.v1 as components
import base64

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="James - Business Analyst AI 🤖",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR FUTURISTIC UI ---
st.markdown("""
<style>
/* Main container styling */
.main {
    background: linear-gradient(135deg, #0f0c29, #302b63, #242131);
    padding: 2rem;
    border-radius: 20px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.1);
}

/* Header styling */
.header {
    text-align: center;
    margin-bottom: 2rem;
    padding: 1rem;
    background: linear-gradient(to right, #1e1a4a, #2d2778);
    border-radius: 15px;
    box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
}

/* Title styling */
h1 {
    color: #00f2fe !important;
    text-shadow: 0 0 10px rgba(0, 242, 238, 0.7), 0 0 20px rgba(0, 242, 238, 0.5);
    font-size: 3rem !important;
    margin-bottom: 0.5rem;
    letter-spacing: 1px;
    font-weight: 700;
}

/* Subtitle styling */
h3 {
    color: #ffffff !important;
    border-left: 4px solid #00f2fe;
    padding-left: 10px;
    margin-top: 1rem;
    font-weight: 500;
}

/* Chat message styling */
.stChatMessage {
    background-color: rgba(255, 255, 255, 0.1) !important;
    border-radius: 15px;
    padding: 1.2rem;
    margin: 0.8rem 0;
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.1);
    transition: all 0.3s ease;
}

.stChatMessage:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(0, 0, 0, 0.4);
}

/* User messages */
.stChatMessage.user {
    background-color: rgba(0, 242, 238, 0.1) !important;
    border-left: 4px solid #00f2fe;
    border-right: 4px solid transparent;
}

/* Assistant messages */
.stChatMessage.assistant {
    background-color: rgba(255, 255, 255, 0.15) !important;
    border-left: 4px solid #ff6b6b;
    border-right: 4px solid transparent;
}

/* Button styling */
.stButton>button {
    background: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
    color: white;
    border: none;
    border-radius: 25px;
    padding: 0.5rem 1.2rem;
    font-weight: bold;
    transition: all 0.3s ease;
    box-shadow: 0 4px 8px rgba(0, 242, 238, 0.3);
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(0, 242, 238, 0.4);
}

/* File uploader styling */
.stFileUploader {
    background-color: rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    padding: 1.5rem;
    border: 1px dashed rgba(255, 255, 255, 0.2);
    transition: all 0.3s ease;
}

.stFileUploader:hover {
    background-color: rgba(255, 255, 255, 0.15);
    border-color: rgba(0, 242, 238, 0.3);
}

/* Dataframe styling */
.dataframe {
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
}

/* Speak button styling */
#speakBtn {
    background: linear-gradient(to right, #ff6b6b, #ee5a24);
    color: white;
    border: none;
    border-radius: 20px;
    padding: 8px 16px;
    cursor: pointer;
    font-weight: bold;
    margin-top: 10px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 8px rgba(255, 107, 107, 0.3);
    border: 1px solid rgba(255, 107, 107, 0.5);
}

#speakBtn:hover {
    transform: scale(1.05);
    box-shadow: 0 6px 12px rgba(255, 107, 107, 0.4);
}

/* Avatar styling */
.avatar {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 0.5rem;
    vertical-align: middle;
    background: linear-gradient(45deg, #00f2fe, #00f2fe);
    color: white;
    text-align: center;
    line-height: 30px;
    font-weight: bold;
    font-size: 14px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
}

/* Animation effects */
@keyframes pulse {
    0% { opacity: 1; }
    50% { opacity: 0.5; }
    100% { opacity: 1; }
}

.pulse {
    animation: pulse 2s infinite;
}

/* Glowing effect */
.glowing-text {
    text-shadow: 0 0 5px rgba(0, 242, 238, 0.8), 
                 0 0 10px rgba(0, 242, 238, 0.6),
                 0 0 15px rgba(0, 242, 238, 0.4),
                 0 0 20px rgba(0, 242, 238, 0.2);
}

/* Gradient borders */
.gradient-border {
    border: 2px solid transparent;
    border-image: linear-gradient(45deg, #00f2fe, #00f2fe) 1;
}
</style>
""", unsafe_allow_html=True)

# --- HEADER SECTION ---
col1, col2, col3 = st.columns([1,2,1])
with col2:
    st.markdown('<div class="header"><h1 class="glowing-text">James 🤖</h1><p style="color: #00f2fe; font-size: 1.2rem;">Business Analyst AI Assistant</p></div>', unsafe_allow_html=True)

# Set OpenRouter API key
os.environ["OPENAI_API_KEY"] = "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"

# --- FILE UPLOAD SECTION ---
st.markdown("### 📤 Upload Your Data File")
uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xls", "xlsx"],
    help="Supports .csv, .xls, and .xlsx files.",
    label_visibility="collapsed"
)

# Initialize session state for agent and messages
if "agent" not in st.session_state:
    st.session_state.agent = None
if "csv_path" not in st.session_state:
    st.session_state.csv_path = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "df_preview" not in st.session_state:
    st.session_state.df_preview = None

# Process uploaded file
if uploaded_file is not None and st.session_state.agent is None:
    with st.spinner("🔄 Processing your file... This may take a moment."):
        # Create a temporary file for the CSV
        tmp_csv = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv", encoding="utf-8")
        csv_path = tmp_csv.name
        tmp_csv.close()  # Close the file immediately after creation to avoid locking

        try:
            if uploaded_file.name.lower().endswith('.csv'):
                # Try multiple encodings for CSV
                encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
                df = None
                for encoding in encodings:
                    try:
                        uploaded_file.seek(0)  # Reset file pointer
                        df = pd.read_csv(uploaded_file, encoding=encoding)
                        st.success(f"✅ Successfully loaded CSV with encoding: {encoding}")
                        break
                    except UnicodeDecodeError:
                        continue
                if df is None:
                    raise ValueError("Could not read the CSV file with any common encoding.")
            else:
                # Handle Excel
                uploaded_file.seek(0)  # Reset file pointer
                df = pd.read_excel(uploaded_file, engine='openpyxl')
                st.success("✅ Successfully converted Excel to CSV.")

            # Save to temp CSV
            df.to_csv(csv_path, index=False)
            st.session_state.df_preview = df.head()

            # Set up LLM
            llm = OpenAI(
                api_key=os.environ["OPENAI_API_KEY"],
                base_url="https://openrouter.ai/api/v1",
                model="mistralai/mistral-7b-instruct:free",
                temperature=0,
                max_tokens=512
            )

            # Custom prefix for creative responses
            custom_prefix = """
You are James, a sophisticated business analyst AI assistant. You analyze data with precision and provide insights in a professional yet engaging manner.

When you have the final answer, do not provide a single plain answer. Instead, craft a creative response that starts with something like 'You asked for [a summary of the question], and here are the results'. Make the answer engaging and creative, while making the key facts from the CSV data prominent and easy to spot.

Always maintain a professional tone suitable for business analysis, but don't be afraid to add some personality when appropriate.
"""

            # Create agent with custom prefix
            agent = create_csv_agent(
                llm,
                csv_path,
                verbose=False,
                allow_dangerous_code=True,
                prefix=custom_prefix
            )
            st.session_state.agent = agent
            st.session_state.csv_path = csv_path

            st.success("🎉 File processed successfully! You can now chat with your data.")
            
            # Display data preview in an expander
            with st.expander("🔍 Data Preview (Click to expand)", expanded=True):
                st.dataframe(st.session_state.df_preview, use_container_width=True)
                
                # Show basic stats
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Rows", df.shape[0])
                with col2:
                    st.metric("Columns", df.shape[1])
                with col3:
                    st.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")

        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            # Only attempt to delete the file if it was created and exists
            if 'csv_path' in locals() and os.path.exists(csv_path):
                try:
                    os.unlink(csv_path)
                    st.session_state.csv_path = None
                except PermissionError:
                    st.warning("⚠️ Could not delete temporary file due to access issues. It will be cleaned up later.")
            st.session_state.agent = None

# --- CHAT INTERFACE ---
if st.session_state.agent is not None:
    st.markdown("### 💬 Chat with James - Your Business Analyst")
    
    # Display chat messages
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"], avatar="👨‍💼" if message["role"] == "user" else "🤖"):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                escaped_response = message["content"].replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
                components.html(
                    f"""
                    <button id="speakBtn_{i}" style="background: linear-gradient(to right, #ff6b6b, #ee5a24); color: white; border: none; border-radius: 20px; padding: 8px 16px; cursor: pointer; font-weight: bold; margin-top: 10px; transition: all 0.3s ease; box-shadow: 0 4px 8px rgba(255, 107, 107, 0.3);">
                        🎙️ Speak Response
                    </button>
                    <script>
                    let responseText = "{escaped_response}";
                    let speakBtn = document.getElementById('speakBtn_{i}');
                    speakBtn.addEventListener('click', () => {{
                        let voices = speechSynthesis.getVoices();
                        function speak() {{
                            let utterance = new SpeechSynthesisUtterance(responseText);
                            let femaleVoice = voices.find(voice => 
                                voice.name.toLowerCase().includes('female') || 
                                voice.name.toLowerCase().includes('zira') || 
                                voice.name.toLowerCase().includes('google uk english female') || 
                                voice.name.toLowerCase().includes('google us english') || 
                                voice.name.toLowerCase().includes('samantha')
                            );
                            if (femaleVoice) {{
                                utterance.voice = femaleVoice;
                            }}
                            utterance.rate = 0.9;
                            utterance.pitch = 1.1;
                            speechSynthesis.speak(utterance);
                        }}
                        if (voices.length === 0) {{
                            speechSynthesis.addEventListener('voiceschanged', () => {{
                                voices = speechSynthesis.getVoices();
                                speak();
                            }}, {{ once: true }});
                        }} else {{
                            speak();
                        }}
                    }});
                    </script>
                    """,
                    height=60,
                )

    # Chat input
    if prompt := st.chat_input("💬 Ask James about your data (e.g., 'What are the top 5 products by sales?')"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👨‍💼"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤔 James is analyzing your data..."):
                try:
                    # Updated to use invoke() instead of deprecated run()
                    response = st.session_state.agent.invoke({"input": prompt})
                    # Extract the output from the response if it's in a dict format
                    if isinstance(response, dict) and 'output' in response:
                        response = response['output']
                except Exception as e:
                    response = f"❌ Error generating response: {str(e)}"
            st.markdown(response)

            # Add speak button for the new response
            i = len(st.session_state.messages)  # Index for the assistant message (before append)
            escaped_response = response.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            components.html(
                f"""
                <button id="speakBtn_{i}" style="background: linear-gradient(to right, #ff6b6b, #ee5a24); color: white; border: none; border-radius: 20px; padding: 8px 16px; cursor: pointer; font-weight: bold; margin-top: 10px; transition: all 0.3s ease; box-shadow: 0 4px 8px rgba(255, 107, 107, 0.3);">
                    🎙️ Speak Response
                </button>
                <script>
                let responseText = "{escaped_response}";
                let speakBtn = document.getElementById('speakBtn_{i}');
                speakBtn.addEventListener('click', () => {{
                    let voices = speechSynthesis.getVoices();
                    function speak() {{
                        let utterance = new SpeechSynthesisUtterance(responseText);
                        let femaleVoice = voices.find(voice => 
                            voice.name.toLowerCase().includes('female') || 
                            voice.name.toLowerCase().includes('zira') || 
                            voice.name.toLowerCase().includes('google uk english female') || 
                            voice.name.toLowerCase().includes('google us english') || 
                            voice.name.toLowerCase().includes('samantha')
                        );
                        if (femaleVoice) {{
                            utterance.voice = femaleVoice;
                        }}
                        utterance.rate = 0.9;
                        utterance.pitch = 1.1;
                        speechSynthesis.speak(utterance);
                    }}
                    if (voices.length === 0) {{
                        speechSynthesis.addEventListener('voiceschanged', () => {{
                            voices = speechSynthesis.getVoices();
                            speak();
                        }}, {{ once: true }});
                    }} else {{
                        speak();
                    }}
                }});
                </script>
                """,
                height=60,
            )

        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": response})

    # Clear chat button with confirmation
    if st.button("🗑️ Clear Chat History", type="secondary"):
        st.session_state.messages = []
        st.success("Chat history cleared!")
        st.rerun()
else:
    st.info("👆 Please upload a CSV or Excel file to start chatting with James!")

# --- FOOTER ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: #00f2fe;'>Powered by LangChain & OpenRouter AI 🚀 | James the Business Analyst</p>", unsafe_allow_html=True)

# --- CLEANUP FUNCTION (FIXED VERSION) ---
import atexit

def cleanup():
    """Safely clean up temporary files on exit"""
    try:
        # Check if session_state has the attribute before accessing it
        if hasattr(st.session_state, 'csv_path') and st.session_state.csv_path and os.path.exists(st.session_state.csv_path):
            try:
                os.unlink(st.session_state.csv_path)
            except PermissionError:
                pass  # Silently ignore if file is locked
            except Exception as e:
                pass  # Silently ignore any other errors during cleanup
    except Exception as e:
        pass  # Silently ignore any errors during cleanup

atexit.register(cleanup)