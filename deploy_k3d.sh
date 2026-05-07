#!/bin/bash
set -e

echo "🚀 SupportIQ Local K3D Deployment"
echo "=================================="

# Load .env
if [ ! -f .env ]; then
    echo "❌ .env file not found!"
    exit 1
fi

export $(cat .env | grep -v '^#' | xargs)

# Install k3d if needed
if ! command -v k3d &> /dev/null; then
    curl -s https://raw.githubusercontent.com/k3d-io/k3d/main/install.sh | bash
fi

# Delete old cluster if exists
CLUSTER_NAME="supportiq"
k3d cluster delete $CLUSTER_NAME 2>/dev/null || true

# Create fresh cluster
echo "🔨 Creating k3d cluster..."
k3d cluster create $CLUSTER_NAME \
    --port "30501:30501@server:0" \
    --agents 1

# Build images
echo "🐳 Building images..."
cd backend && docker build -t supportiq-backend:latest . && cd ..
cd frontend && docker build -t supportiq-frontend:latest . && cd ..

# Import to k3d
echo "📥 Importing images..."
k3d image import supportiq-backend:latest -c $CLUSTER_NAME
k3d image import supportiq-frontend:latest -c $CLUSTER_NAME

# Create namespace
kubectl create namespace supportiq

# Create secrets
kubectl create secret generic supportiq-secrets \
    --from-literal=GROQ_API_KEY="$GROQ_API_KEY" \
    --from-literal=JIRA_SERVER="$JIRA_SERVER" \
    --from-literal=JIRA_USER="$JIRA_USER" \
    --from-literal=JIRA_API_TOKEN="$JIRA_API_TOKEN" \
    --from-literal=JIRA_PROJECT_KEY="$JIRA_PROJECT_KEY" \
    -n supportiq

# Deploy
kubectl apply -f k8s/manifests.yaml

# Wait
echo "⏳ Waiting for pods..."
kubectl wait --for=condition=available --timeout=180s deployment/backend -n supportiq
kubectl wait --for=condition=available --timeout=180s deployment/frontend -n supportiq

echo ""
echo "✅ Done!"
echo "📊 Open: http://localhost:30501"
echo ""
echo "Check status: kubectl get pods -n supportiq"
echo "View logs:    kubectl logs -f deployment/backend -n supportiq"
