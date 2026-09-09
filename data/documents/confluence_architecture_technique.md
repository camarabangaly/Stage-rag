# Architecture technique - Vue d'ensemble

## Stack principale

- Backend : FastAPI (Python) pour les microservices
- Frontend : React avec TypeScript
- Base de données : PostgreSQL 14 (migration vers 16 prévue en 2026)
- Cache : Redis
- Orchestration : Kubernetes (migration en cours, cf. compte-rendu du 10 juin 2026)
- CI/CD : GitLab CI

## Microservices principaux

- `billing-service` : gestion de la facturation
- `client-service` : gestion des données clients
- `stock-service` : gestion des stocks et inventaire
