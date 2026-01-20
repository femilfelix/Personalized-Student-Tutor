# Import required libraries for the application
import streamlit as st  # Web application framework for creating the UI
import os  # Operating system interface for file operations
import tempfile  # Temporary file creation and management
import random  # Random number generation for quiz shuffling
from PyPDF2 import PdfReader  # Library for reading and extracting text from PDF files
from sentence_transformers import SentenceTransformer  # AI model for creating text embeddings
from transformers import pipeline  # Hugging Face transformers for question answering
import faiss  # Facebook AI Similarity Search for vector database
import numpy as np  # Numerical computing library for array operations

# Configure the Streamlit page appearance and layout
st.set_page_config(
    page_title="Personal Notes Tutor",  # Title shown in browser tab
    page_icon="📚",  # Emoji icon for the page
    layout="wide"  # Use wide layout for better space utilization
)

# Initialize session state variables to maintain app state across interactions
if 'pdf_processed' not in st.session_state:
    st.session_state.pdf_processed = False  # Flag to track if PDF has been processed
if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None  # FAISS vector index for similarity search
if 'chunks' not in st.session_state:
    st.session_state.chunks = None  # Text chunks created from PDF content
if 'pdf_text' not in st.session_state:
    st.session_state.pdf_text = ""  # Raw text extracted from PDF
if 'quiz_questions' not in st.session_state:
    st.session_state.quiz_questions = None  # Generated quiz questions
if 'quiz_answers' not in st.session_state:
    st.session_state.quiz_answers = {}  # User's selected answers for each question
if 'quiz_feedback' not in st.session_state:
    st.session_state.quiz_feedback = {}  # Feedback state for each question (checked or not)

@st.cache_resource  # Cache the models to avoid reloading on every run
def load_models():
    """Load the AI models once and cache them for better performance"""
    with st.spinner("Loading AI models... (this may take a minute on first run)"):
        # Load sentence transformer model for creating text embeddings
        embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

        # Load question answering pipeline using a smaller, efficient model
        qa_pipeline = pipeline(
            "question-answering",  # Task type for the pipeline
            model="deepset/roberta-base-squad2",  # Pre-trained QA model
            tokenizer="deepset/roberta-base-squad2",  # Matching tokenizer
            device=-1  # Force CPU usage to avoid GPU compatibility issues
        )

    return embedding_model, qa_pipeline  # Return both models for use in the app

def extract_text_from_pdf(pdf_file):
    """Extract all text content from an uploaded PDF file"""
    pdf_reader = PdfReader(pdf_file)  # Create PDF reader object
    text = ""  # Initialize empty string to store extracted text
    for page in pdf_reader.pages:  # Iterate through each page in the PDF
        text += page.extract_text()  # Extract text from current page and append
    return text  # Return the complete extracted text

def create_vectorstore(text, embedding_model):
    """Create a FAISS vector database from text for semantic search"""
    # Initialize variables for text chunking
    chunks = []  # List to store text chunks
    chunk_size = 1000  # Maximum characters per chunk
    chunk_overlap = 200  # Characters to overlap between chunks

    words = text.split()  # Split text into individual words
    current_chunk = []  # Current chunk being built
    current_length = 0  # Current length of chunk in characters

    # Process each word to create overlapping chunks
    for word in words:
        current_chunk.append(word)  # Add word to current chunk
        current_length += len(word) + 1  # Update length (+1 for space)

        if current_length >= chunk_size:  # If chunk is full
            chunk_text = " ".join(current_chunk)  # Join words into text
            chunks.append(chunk_text)  # Add chunk to list

            # Start new chunk with overlap for continuity
            overlap_start = max(0, len(current_chunk) - chunk_overlap // 10)  # Calculate overlap start position
            current_chunk = current_chunk[overlap_start:]  # Keep overlapping words
            current_length = sum(len(w) + 1 for w in current_chunk)  # Recalculate length

    # Add any remaining words as final chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    # Create vector embeddings for all chunks using the AI model
    embeddings = embedding_model.encode(chunks)

    # Create FAISS index for efficient similarity search
    dimension = embeddings.shape[1]  # Get embedding dimension
    index = faiss.IndexFlatIP(dimension)  # Inner product index (cosine similarity)
    faiss.normalize_L2(embeddings)  # Normalize vectors for cosine similarity
    index.add(embeddings.astype('float32'))  # Add embeddings to index

    return index, chunks  # Return index and chunks for later use

def generate_quiz_questions(text, num_questions=5):
    """Generate fill-in-the-blank quiz questions from the input text"""
    # Extract sentences from text and filter for suitable quiz candidates
    sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 15 and len(s.split()) > 5]

    # If not enough good sentences, use shorter ones as fallback
    if len(sentences) < num_questions:
        sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 10 and len(s.split()) > 4]

    quiz_questions = []  # List to store generated questions
    used_sentences = set()  # Track sentences already used to avoid duplicates

    # Generate up to the requested number of questions
    for i in range(min(num_questions, len(sentences))):
        # Get available sentences not yet used
        available_sentences = [s for s in sentences if s not in used_sentences]
        if not available_sentences:
            break  # No more sentences available

        # Randomly select a sentence for this question
        sentence = random.choice(available_sentences)
        used_sentences.add(sentence)
        words = sentence.split()

        # Only process sentences with enough words
        if len(words) > 4:
            # Count word frequencies to prefer unique words
            word_counts = {}
            for word in words:
                word_counts[word.lower()] = word_counts.get(word.lower(), 0) + 1

            # Find meaningful words (not first/last, alphanumeric, long enough)
            meaningful_words = [(idx + 1, word) for idx, word in enumerate(words[1:-1])
                              if len(word) > 3 and word.isalnum() and word_counts[word.lower()] == 1]

            candidate_words = None

            # Prefer words that appear only once in the sentence
            if meaningful_words:
                candidate_words = meaningful_words
            else:
                # Fallback: any meaningful words if no unique ones found
                meaningful_words_fallback = [(idx + 1, word) for idx, word in enumerate(words[1:-1])
                                          if len(word) > 3 and word.isalnum()]
                if meaningful_words_fallback:
                    candidate_words = meaningful_words_fallback
                else:
                    continue  # Skip sentence if no suitable words

            # Select random word to be the answer and create blank
            blank_index, correct_answer = random.choice(candidate_words)
            words[blank_index] = "_____"  # Replace word with blank
            question_text = "Fill in the blank: " + " ".join(words) + "?"

            # Generate plausible wrong answers
            wrong_answers = []
            all_words = set(text.split()[:200])  # Use first 200 words from text

            # First try: find words of similar length
            similar_words = [w for w in all_words if len(w) == len(correct_answer) and w != correct_answer]

            # Add up to 3 similar words as distractors
            for j in range(min(3, len(similar_words))):
                wrong_answers.append(similar_words[j])

            # Fill remaining slots with random words if needed
            while len(wrong_answers) < 3:
                random_word = random.choice(list(all_words))
                if random_word not in wrong_answers and random_word != correct_answer:
                    wrong_answers.append(random_word)

            # Store the complete question data
            quiz_questions.append({
                'question': question_text,  # The fill-in-the-blank question
                'correct': correct_answer,  # The correct answer word
                'options': [correct_answer] + wrong_answers,  # All answer options (shuffled later)
                'context': sentence  # Original sentence for reference
            })

    return quiz_questions  # Return list of generated quiz questions

def main():
    """Main function that defines the Streamlit application layout and logic"""
    st.title("📚 Personal Notes Tutor")  # Display main application title
    st.markdown("Upload your PDF notes and get AI-powered Q&A and quiz generation!")  # App description

    # Load AI models with loading indicator
    with st.spinner("Loading AI models..."):
        embedding_model, qa_pipeline = load_models()  # Load cached models

    # Create sidebar for PDF upload and processing
    with st.sidebar:
        st.header("📄 Upload PDF")  # Sidebar section header
        uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")  # File upload widget

        # Process PDF when file is uploaded and button is clicked
        if uploaded_file is not None:
            if st.button("Process PDF", type="primary"):  # Primary action button
                # Step 1: Extract text from PDF
                with st.spinner("Extracting text from PDF..."):
                    pdf_text = extract_text_from_pdf(uploaded_file)  # Extract text content
                    st.session_state.pdf_text = pdf_text  # Store in session state

                # Step 2: Create vector database for semantic search
                with st.spinner("Creating knowledge base... (this may take a moment)"):
                    faiss_index, chunks = create_vectorstore(pdf_text, embedding_model)  # Create searchable index
                    st.session_state.faiss_index = faiss_index  # Store FAISS index
                    st.session_state.chunks = chunks  # Store text chunks
                    st.session_state.pdf_processed = True  # Mark PDF as processed

                st.success(f"PDF processed successfully! Found {len(chunks)} text chunks.")  # Success message

        # Show ready status if PDF has been processed
        if st.session_state.pdf_processed:
            st.success("✅ PDF Ready for Q&A and Quiz Generation")  # Confirmation message

    # Main content area - only show when PDF is processed
    if st.session_state.pdf_processed:
        tab1, tab2 = st.tabs(["❓ Ask Questions", "📝 Generate Quiz"])  # Create two main tabs

        # First tab: Question and Answer functionality
        with tab1:
            st.header("Ask Questions About Your Notes")  # Tab header

            # Text input for user questions
            question = st.text_input("Enter your question:", placeholder="What is the main concept discussed in chapter 3?")

            # Process question when button is clicked
            if st.button("Get Answer", type="primary"):
                if question.strip():  # Check if question is not empty
                    with st.spinner("Finding answer..."):  # Show loading indicator
                        try:
                            # Step 1: Convert question to vector embedding
                            question_embedding = embedding_model.encode([question])
                            faiss.normalize_L2(question_embedding)  # Normalize for cosine similarity

                            # Step 2: Search for most similar text chunks in FAISS index
                            distances, indices = st.session_state.faiss_index.search(question_embedding.astype('float32'), k=3)

                            # Step 3: Retrieve the most relevant text chunks
                            relevant_chunks = [st.session_state.chunks[i] for i in indices[0]]

                            # Step 4: Combine relevant chunks for context
                            context = " ".join(relevant_chunks)

                            # Step 5: Use QA model to extract answer from context
                            result = qa_pipeline(question=question, context=context)
                            answer = result['answer']

                            # Display the answer
                            st.success("Answer found!")
                            st.write("**Answer:**")
                            st.write(answer)

                            # Show supporting context in expandable sections
                            st.write("**Relevant Context:**")
                            for i, chunk in enumerate(relevant_chunks, 1):
                                with st.expander(f"Context {i}"):  # Expandable context sections
                                    st.write(chunk[:500] + "..." if len(chunk) > 500 else chunk)  # Truncate long chunks

                        except Exception as e:  # Handle any errors during processing
                            st.error(f"Error processing question: {str(e)}")
                else:
                    st.warning("Please enter a question.")  # Warn if question is empty

        # Second tab: Quiz generation and answering
        with tab2:
            st.header("Generate Practice Quiz")  # Tab header

            # Create two columns for quiz controls
            col1, col2 = st.columns([2, 1])  # 2:1 ratio for layout

            with col1:
                # Slider to select number of questions
                num_questions = st.slider("Number of questions:", min_value=3, max_value=10, value=5)

            with col2:
                # Button to generate new quiz
                if st.button("Generate New Quiz", type="primary"):
                    with st.spinner("Generating quiz questions..."):  # Show loading during generation
                        quiz_questions = generate_quiz_questions(st.session_state.pdf_text, num_questions)
                        if quiz_questions:  # If questions were successfully generated
                            st.session_state.quiz_questions = quiz_questions  # Store questions
                            st.session_state.quiz_answers = {}  # Reset user answers
                            st.session_state.quiz_feedback = {}  # Reset feedback state
                            # Shuffle answer options for each question to randomize order
                            for i, q in enumerate(quiz_questions, 1):
                                options_key = f"options_{i}"  # Unique key for each question's options
                                st.session_state[options_key] = q['options'].copy()  # Copy options
                                random.shuffle(st.session_state[options_key])  # Randomize order
                            st.success(f"Generated {len(quiz_questions)} quiz questions!")  # Success message
                        else:
                            st.error("Could not generate quiz questions. Try uploading a longer PDF.")  # Error message

            # Display quiz questions if they exist
            if st.session_state.quiz_questions:
                st.markdown("---")  # Visual separator

                # Loop through each quiz question
                for i, q in enumerate(st.session_state.quiz_questions, 1):
                    st.subheader(f"Question {i}")  # Question number header
                    st.write(q['question'])  # Display the question text

                    # Create radio button options for this question
                    options_key = f"options_{i}"  # Get shuffled options for this question
                    selected_answer = st.radio(
                        f"Select your answer for question {i}:",  # Hidden label
                        st.session_state[options_key],  # Shuffled answer options
                        key=f"q_{i}",  # Unique key for this question
                        label_visibility="collapsed",  # Hide the label
                        index=None  # Start with no selection
                    )

                    # Store the user's selected answer
                    st.session_state.quiz_answers[i] = selected_answer

                    # Create check button and feedback columns
                    check_key = f"check_{i}"  # Unique key for check button
                    feedback_key = f"feedback_{i}"  # Unique key for feedback display

                    col_a, col_b = st.columns([1, 4])  # Layout: button column and feedback column
                    with col_a:
                        # Check answer button for this question
                        if st.button(f"Check", key=check_key, help=f"Check answer for question {i}"):
                            if selected_answer:  # If user selected an answer
                                st.session_state.quiz_feedback[i] = True  # Mark as checked
                            else:
                                st.session_state.quiz_feedback[i] = False  # Mark as not checked

                    with col_b:
                        # Display feedback if question has been checked
                        if i in st.session_state.quiz_feedback:
                            if st.session_state.quiz_feedback[i] is False:
                                st.warning("Please select an answer first.")  # No answer selected
                            elif st.session_state.quiz_answers.get(i) == q['correct']:
                                st.success("✅ Correct!")  # Correct answer
                            else:
                                st.error(f"❌ Incorrect. Correct answer: **{q['correct']}**")  # Wrong answer

                    st.markdown("---")  # Separator between questions

                # Button to clear/reset the current quiz
                if st.button("Clear Quiz"):
                    st.session_state.quiz_questions = None  # Remove quiz questions
                    st.session_state.quiz_answers = {}  # Clear user answers
                    st.session_state.quiz_feedback = {}  # Clear feedback state
                    # Clear shuffled options for all possible questions (1-10)
                    for i in range(1, 11):
                        options_key = f"options_{i}"
                        if options_key in st.session_state:
                            del st.session_state[options_key]  # Remove option storage
                    st.success("Quiz cleared!")  # Confirmation message
            else:
                st.info("Click 'Generate New Quiz' to create practice questions from your PDF!")  # Instructions when no quiz

    else:
        # Welcome screen shown when no PDF has been processed yet
        st.info("👋 Welcome! Please upload a PDF file from the sidebar to get started.")  # Welcome message

        # Feature overview and instructions in markdown
        st.markdown("""
        ## Features:
        - 📄 **PDF Upload**: Upload your study notes or textbooks
        - ❓ **AI Q&A**: Ask questions and get answers based on your documents
        - 📝 **Quiz Generation**: Generate practice quizzes automatically
        - 🔍 **Smart Search**: Uses advanced AI to find relevant information

        ## How to Use:
        1. Upload a PDF file using the sidebar
        2. Click "Process PDF" to analyze your document
        3. Ask questions or generate quizzes!
        """)

# Execute the main function when script is run directly (not imported as module)
if __name__ == "__main__":
    main()  # Start the Streamlit application