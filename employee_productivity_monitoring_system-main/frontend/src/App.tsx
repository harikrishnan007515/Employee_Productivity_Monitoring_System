import { Toaster } from 'react-hot-toast';
import Dashboard from './components/Dashboard';
import './App.css';

function App() {
  return (
    <>
      <Toaster
        position="top-right"
        toastOptions={{
          style: {
            background: '#16202a',
            color: '#dbe7f5',
            border: '1px solid #2f4154',
          },
        }}
      />
      <Dashboard />
    </>
  );
}

export default App;
