FROM node:24-alpine

ENV NODE_ENV=production
WORKDIR /app

COPY package.json ./
COPY server.js ./
COPY public/ ./public/

EXPOSE 8080

CMD ["npm", "start"]
