'use client';

import { useState, useEffect } from 'react';
import LandingPage from '@/components/LandingPage';
import MainApp from '@/components/MainApp';
import { apiFetch } from '@/utils/apiClient';
import { API_ENDPOINTS } from '@/config/api';

export default function App() {
  const [showMainApp, setShowMainApp] = useState(false);
  const [isCheckingAuth, setIsCheckingAuth] = useState(true);

  useEffect(() => {
    const checkAuth = async () => {
      try {
        const response = await apiFetch(API_ENDPOINTS.whoami);
        if (response.ok) {
          setShowMainApp(true);
        }
      } catch (error) {
        console.error('Auth check failed:', error);
      } finally {
        setIsCheckingAuth(false);
      }
    };
    checkAuth();
  }, []);

  const handleChooseNewApp = () => {
    setShowMainApp(true);
  };

  const handleLogout = () => {
    setShowMainApp(false);
  };

  if (isCheckingAuth) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500"></div>
      </div>
    );
  }

  if (showMainApp) {
    return <MainApp onLogout={handleLogout} />;
  }

  return <LandingPage onChooseNewApp={handleChooseNewApp} />;
}