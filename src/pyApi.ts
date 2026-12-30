/** Base URL for the Python LAS service (weights, playground, simulations, chamber). */
export const LAS_SERVICE_URL =
  (import.meta.env.VITE_LAS_SERVICE_URL as string | undefined) ??
  `${location.protocol}//${location.hostname}:8796`

export function serviceFetch(path: string, init?: RequestInit): Promise<Response> {
  return fetch(`${LAS_SERVICE_URL}${path}`, init)
}
