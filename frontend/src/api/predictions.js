const BASE_URL = 'http://localhost:5000/api/predictions';

const getAuthHeader = () => {
  const token = localStorage.getItem('token');
  if (!token) {
    throw new Error('No authentication token found');
  }
  return {
    'Content-Type': 'application/json',
    'Authorization': `Bearer ${token}`,
  };
};

const handleUnauthorized = (response) => {
  if (response.status === 401) {
    localStorage.removeItem('token');
    localStorage.removeItem('email');
    window.location.reload();
  }
};

export const createPrediction = async (text) => {
  const response = await fetch(BASE_URL, {
    method: 'POST',
    headers: getAuthHeader(),
    body: JSON.stringify({ text }),
  });

  handleUnauthorized(response);

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || 'Failed to create prediction');
  }

  return data;
};

export const getPredictions = async () => {
  const response = await fetch(BASE_URL, {
    method: 'GET',
    headers: getAuthHeader(),
  });

  handleUnauthorized(response);

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || 'Failed to fetch predictions');
  }

  return data;
};

export const updatePrediction = async (id, notes) => {
  const response = await fetch(`${BASE_URL}/${id}`, {
    method: 'PUT',
    headers: getAuthHeader(),
    body: JSON.stringify({ notes }),
  });

  handleUnauthorized(response);

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.error || 'Failed to update prediction');
  }

  return data;
};

export const deletePrediction = async (id) => {
  const response = await fetch(`${BASE_URL}/${id}`, {
    method: 'DELETE',
    headers: getAuthHeader(),
  });

  handleUnauthorized(response);

  if (!response.ok) {
    const data = await response.json();
    throw new Error(data.error || 'Failed to delete prediction');
  }

  return true;
};
