import { useCallback, useEffect, useState } from 'react'
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null), [error, setError] = useState<string | null>(null), [loading, setLoading] = useState(true)
  const run = useCallback(() => { setLoading(true); setError(null); fn().then(setData).catch(e => setError(e.message)).finally(() => setLoading(false)) }, deps) // eslint-disable-line
  useEffect(run, [run])
  return { data, error, loading, retry: run }
}
