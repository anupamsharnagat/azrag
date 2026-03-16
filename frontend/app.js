function ragApp() {
    return {
        messages: [
            { role: 'ai', text: 'Hello! Please upload your PDF (e.g., Annual Report) to begin. We specialize in reading tables and complex structures.' }
        ],
        currentQuery: '',
        uploadedFileName: null,
        isUploading: false,
        isTyping: false,

        async handleFileUpload(event) {
            const file = event.target.files[0];
            if (!file) return;

            this.uploadedFileName = "Uploading... " + file.name;
            this.isUploading = true;

            const formData = new FormData();
            formData.append('file', file);

            try {
                // Adjust this URL to match your deployed FastAPI backend if needed
                const response = await fetch('http://localhost:8000/api/upload', {
                    method: 'POST',
                    body: formData,
                });

                const result = await response.json();

                if (response.ok) {
                    this.uploadedFileName = file.name;
                    this.pushMessage('ai', `Successfully parsed <b>${file.name}</b> and indexed ${result.total_chunks_indexed} paragraphs/tables. You can now ask questions!`);
                } else {
                    this.uploadedFileName = null;
                    this.pushMessage('ai', `Error: ${result.detail || 'Upload failed'}`);
                }
            } catch (error) {
                console.error("Upload error:", error);
                this.uploadedFileName = null;
                this.pushMessage('ai', "Failed to connect to the backend server. Make sure FastAPI is running.");
            } finally {
                this.isUploading = false;
            }
        },

        async sendMessage() {
            if (!this.currentQuery.trim() || !this.uploadedFileName) return;

            const query = this.currentQuery;
            this.pushMessage('user', query);
            this.currentQuery = '';

            this.isTyping = true;
            this.scrollToBottom();

            try {
                const response = await fetch('http://localhost:8000/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: query }),
                });

                const result = await response.json();

                if (response.ok) {
                    this.pushMessage('ai', this.formatText(result.answer));
                } else {
                    this.pushMessage('ai', `Error: ${result.detail || 'Failed to fetch answer'}`);
                }
            } catch (error) {
                console.error("Chat error:", error);
                this.pushMessage('ai', "Failed to connect to the chat backend.");
            } finally {
                this.isTyping = false;
                this.scrollToBottom();
            }
        },

        pushMessage(role, text) {
            this.messages.push({ role, text });
            this.scrollToBottom();
        },

        // Very basic markdown formatting for bold and newlines
        formatText(text) {
            return text
                .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                .replace(/\n/g, '<br/>');
        },

        scrollToBottom() {
            setTimeout(() => {
                const box = document.getElementById('chatBox');
                if (box) {
                    box.scrollTop = box.scrollHeight;
                }
            }, 100);
        }
    }
}
