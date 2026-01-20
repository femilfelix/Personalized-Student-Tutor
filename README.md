# 📚 Personal Notes Tutor

An AI-powered study assistant that uses Retrieval-Augmented Generation (RAG) to help you learn from your PDF notes and documents.

## Features

- **📄 PDF Upload**: Upload your study notes, textbooks, or any PDF document
- **❓ Smart Q&A**: Ask questions in natural language and get answers based on your documents
- **📝 Quiz Generation**: Automatically generate practice quizzes with multiple-choice questions
- **🔍 Context-Aware**: Uses advanced AI to find and cite relevant information from your documents
- **🚀 No-Cost Models**: Uses efficient, free models from Hugging Face

## Technology Stack

- **Streamlit**: Web interface
- **LangChain**: RAG framework
- **Hugging Face Transformers**: AI models for Q&A
- **FAISS**: Vector database for efficient similarity search
- **Sentence Transformers**: Text embeddings
- **PyPDF2**: PDF text extraction

## Installation & Setup

1. **Clone or download** this project
2. **Create virtual environment** (already done):
   ```bash
   python -m venv venv
   ```
3. **Activate virtual environment**:
   - Windows: `.\venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`
4. **Install dependencies** (already done):
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## How to Use

1. **Upload PDF**: Use the sidebar to upload your PDF document
2. **Process Document**: Click "Process PDF" to analyze and index your document
3. **Ask Questions**: Switch to the "Ask Questions" tab and type your questions
4. **Generate Quizzes**: Switch to the "Generate Quiz" tab to create practice questions

## AI Models Used

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (for text similarity)
- **Q&A Model**: `deepset/roberta-base-squad2` (for question answering)

These are efficient, high-quality models that work well for document Q&A without requiring expensive GPUs.

## Features in Detail

### Q&A System
- Uses RAG (Retrieval-Augmented Generation) to find relevant information
- Provides direct answers plus supporting context
- Handles complex questions about your documents

### Quiz Generation
- Automatically creates multiple-choice questions
- Generates wrong answers to make quizzes challenging
- Shows correct answers immediately for learning

### Document Processing
- Splits long documents into manageable chunks
- Creates vector embeddings for semantic search
- Maintains context across document sections

## Requirements

- Python 3.8+
- Internet connection (for downloading models on first run)
- PDF documents with extractable text

## Troubleshooting

- **Slow first run**: Models download on first use (~500MB total)
- **PDF not processing**: Ensure PDF has selectable text (not just images)
- **Memory issues**: For very large PDFs, consider splitting them or using a machine with more RAM

## Future Enhancements

- Support for multiple document types (DOCX, TXT)
- Advanced quiz types (true/false, short answer)
- Progress tracking and study analytics
- Audio questions and answers
- Mobile-responsive design

---

Built with ❤️ using open-source AI models and frameworks.