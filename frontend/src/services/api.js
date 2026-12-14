
import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://localhost:8000",
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 180000,
});

export const checkHealth = async () => {
  const { data } = await api.get("/api/health");
  return data;
};

export const startResearch = async (payload) => {
  const { data } = await api.post("/api/research", payload);
  return data;
};

export const resumeResearch = async (threadId, answers) => {
  const { data } = await api.post(
    `/api/research/${threadId}/resume`,
    answers
  );
  return data;
};

export default api;
