# Tiny-ML Platform 🤖

A lightweight, full-stack machine learning platform designed for easy model deployment, management, and inference. Built with modern web technologies and containerized for seamless deployment.

## Overview

Tiny-ML is a monorepo-based platform that simplifies machine learning workflows. It provides an intuitive interface for uploading models, running inferences, and managing ML resources without complex infrastructure setup.

## Features

✨ **Key Capabilities:**
- 🚀 Easy model upload and management
- 🎯 Real-time ML inference through REST API and WebSocket
- 🔐 JWT-based authentication and authorization
- 📊 Model versioning and tracking
- 🐳 Fully containerized with Docker
- 📁 File upload and storage management
- ⚡ Rate limiting and security best practices
- 🔄 Real-time updates with WebSocket support

## Tech Stack

### Frontend
- **Framework**: React with TypeScript
- **Build Tool**: Vite
- **Styling**: Modern CSS/TailwindCSS

### Backend
- **Runtime**: Node.js (Express.js)
- **Language**: TypeScript
- **Database**: SQLite with Prisma ORM
- **Authentication**: JWT (JSON Web Tokens)
- **Real-time**: Socket.IO
- **Security**: Helmet, CORS, Rate Limiting
- **Logging**: Winston

### ML Service
- **Runtime**: Python
- **Framework**: FastAPI/Flask-based service
- **Model Support**: TensorFlow, PyTorch, scikit-learn compatible

### Infrastructure
- **Containerization**: Docker & Docker Compose
- **Architecture**: Microservices (Frontend, Backend, ML Service)

## Project Structure

```
Tiny-ML/
├── apps/
│   ├── frontend/              # React + Vite web application
│   ├── backend/               # Express.js REST API & WebSocket server
│   └── ml-service/            # Python-based ML inference service
├── packages/
│   └── shared-types/          # Shared TypeScript type definitions
├── docker-compose.yml         # Multi-container orchestration
├── package.json               # Root monorepo configuration
└── .env.example              # Environment variables template
```

## Getting Started

### Prerequisites
- Node.js >= 18
- Python >= 3.8
- Docker & Docker Compose (for containerized deployment)
- npm or yarn

### Local Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/vaibhav07rawat/Tiny-ML.git
   cd Tiny-ML
   ```

2. **Install dependencies**
   ```bash
   npm run install:all
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

4. **Set up the database**
   ```bash
   npm run db:migrate
   npm run db:seed
   ```

5. **Start development servers**
   
   Terminal 1 - Backend:
   ```bash
   npm run dev:backend
   ```
   
   Terminal 2 - Frontend:
   ```bash
   npm run dev:frontend
   ```
   
   Terminal 3 - ML Service:
   ```bash
   cd apps/ml-service
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   python main.py
   ```

### Docker Deployment

Deploy the entire stack with a single command:

```bash
docker-compose up -d
```

This will:
- Start the frontend on `http://localhost:3000`
- Start the backend API on `http://localhost:4000`
- Start the ML service on `http://localhost:8000`

## API Documentation

### Backend Endpoints

**Base URL**: `http://localhost:4000`

### Authentication
- `POST /auth/register` - Register new user
- `POST /auth/login` - Login and get JWT token
- `POST /auth/refresh` - Refresh JWT token

### Models
- `GET /api/models` - List all models
- `POST /api/models` - Upload new model
- `GET /api/models/:id` - Get model details
- `DELETE /api/models/:id` - Delete model

### Inference
- `POST /api/infer` - Run model inference
- `POST /api/infer/batch` - Batch inference

### WebSocket Events
- `connect` - Establish WebSocket connection
- `inference:start` - Start inference process
- `inference:complete` - Inference completed with results
- `error` - Error occurred during processing

## Environment Variables

Create a `.env` file based on `.env.example`:

```env
# Backend
BACKEND_PORT=4000
NODE_ENV=development
JWT_SECRET=your_secure_jwt_secret_here
JWT_REFRESH_SECRET=your_secure_refresh_secret_here
DATABASE_URL=file:./prisma/dev.db

# ML Service
ML_PORT=8000
NODE_CALLBACK_URL=http://localhost:4000/internal
MODEL_STORE_PATH=./models
UPLOAD_PATH=./uploads

# Frontend
VITE_API_URL=http://localhost:4000
VITE_WS_URL=http://localhost:4000
VITE_APP_NAME=TinyML Platform
```

## Development Scripts

```bash
# Development
npm run dev:frontend          # Start frontend dev server
npm run dev:backend           # Start backend dev server

# Production builds
npm run build:frontend        # Build frontend
npm run build:backend         # Build backend

# Type checking
npm run type-check           # Type check all workspaces

# Database
npm run db:migrate           # Run database migrations
npm run db:seed              # Seed database with sample data
```

## Project Statistics

- **Language Composition**: 
  - Python: 82.4%
  - TypeScript: 17.1%
  - Dockerfile: 0.5%

## Security Features

- 🔒 JWT-based authentication
- 🛡️ Helmet.js for HTTP headers protection
- ⚠️ Express rate limiting to prevent abuse
- 🔐 Bcrypt password hashing
- 🌐 CORS configuration
- 📝 Comprehensive logging with Winston

## Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support & Documentation

- 📖 Check the [Wiki](https://github.com/vaibhav07rawat/Tiny-ML/wiki) for detailed documentation
- 🐛 Report issues on the [Issues page](https://github.com/vaibhav07rawat/Tiny-ML/issues)
- 💬 Start a [Discussion](https://github.com/vaibhav07rawat/Tiny-ML/discussions) for questions

## Roadmap

- [ ] Model marketplace integration
- [ ] Advanced model analytics
- [ ] Multi-GPU support
- [ ] Model quantization tools
- [ ] Automated model benchmarking
- [ ] CI/CD pipeline integration

## Contact

For questions or inquiries, please reach out to [@vaibhav07rawat](https://github.com/vaibhav07rawat).

---

**Made with ❤️ by Vaibhav Rawat**
