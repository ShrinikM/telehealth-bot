import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';

type FieldSection = 'patient' | 'symptoms' | 'vitals' | 'hospital';
type ValueType = 'text' | 'number' | 'category';

type PublicChoice = {
  value: string;
  label: string;
};

type PublicFieldConfig = {
  name: string;
  section: FieldSection;
  label: string;
  description: string;
  question: string;
  unit: string | null;
  helper_text: string | null;
  allow_unknown: boolean;
  value_type: ValueType;
  required: boolean;
  ask_in_chat: boolean;
  choices: PublicChoice[];
  choices_available: boolean;
};

type PublicConfigResponse = {
  classifier_ready: boolean;
  classifier_message: string;
  disclaimer: string;
  urgency_levels: string[];
  fields: PublicFieldConfig[];
};

type PredictionFactor = {
  field: string;
  label: string;
  value: string;
  direction: 'toward' | 'away';
};

type TriageResult = {
  urgency: 'Low' | 'Medium' | 'High';
  explanation: string;
  factors?: PredictionFactor[];
  confidence: number | null;
  confidence_is_calibrated: boolean;
};

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

const PATIENT_SECTIONS: { key: FieldSection; title: string }[] = [
  { key: 'patient', title: 'Patient information' },
  { key: 'symptoms', title: 'Symptoms' },
  { key: 'vitals', title: 'Vital signs' },
];

export default function App() {
  const [config, setConfig] = useState<PublicConfigResponse | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [panelError, setPanelError] = useState<string | null>(null);
  const [step, setStep] = useState<'form' | 'review'>('form');
  const [showSettings, setShowSettings] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [result, setResult] = useState<TriageResult | null>(null);

  const loadConfig = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/config`);
      if (!res.ok) throw new Error('config fetch failed');
      const data = (await res.json()) as PublicConfigResponse;
      setConfig(data);
      setConfigError(null);

      const groupField = data.fields.find((f) => f.name === 'group');
      if (groupField && groupField.choices.length > 0) {
        setValues((prev) =>
          prev.group ? prev : { ...prev, group: groupField.choices[0].value }
        );
      }
    } catch {
      setConfigError("Configuration couldn't load. Please try again.");
    }
  }, []);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig]);

  const fieldsBySection = useMemo(() => {
    const grouped: Record<FieldSection, PublicFieldConfig[]> = {
      patient: [],
      symptoms: [],
      vitals: [],
      hospital: [],
    };
    if (!config) return grouped;
    for (const field of config.fields) {
      grouped[field.section].push(field);
    }
    return grouped;
  }, [config]);

  const setFieldValue = (name: string, val: string) => {
    setValues((prev) => ({ ...prev, [name]: val }));
    setFieldErrors((prev) => {
      if (!prev[name]) return prev;
      const next = { ...prev };
      delete next[name];
      return next;
    });
    setPanelError(null);
  };

  const validateAll = (): boolean => {
    if (!config) return false;
    const errors: Record<string, string> = {};

    for (const field of config.fields) {
      const raw = (values[field.name] ?? '').trim();

      if (field.required && !raw) {
        errors[field.name] =
          field.section === 'hospital'
            ? `Select ${field.label.toLowerCase()} in Hospital settings.`
            : field.value_type === 'category'
              ? `Please choose an option for ${field.label.toLowerCase()}.`
              : `Please enter ${field.label.toLowerCase()}.`;
        continue;
      }

      if (!raw) continue;

      if (field.value_type === 'number') {
        const parsed = Number(raw);
        if (!Number.isFinite(parsed)) {
          errors[field.name] = `Enter a valid number for ${field.label.toLowerCase()}.`;
        }
      }
    }

    setFieldErrors(errors);
    const errorList = Object.values(errors);
    if (errorList.length > 0) {
      setPanelError(errorList[0]);
      if (errors.group || errors.patients_per_hour) {
        setShowSettings(true);
      }
      return false;
    }

    setPanelError(null);
    return true;
  };

  const handleReview = (e: FormEvent) => {
    e.preventDefault();
    if (!validateAll()) return;
    setStep('review');
  };

  const handleReset = () => {
    const groupValue = values.group;
    setValues(groupValue ? { group: groupValue } : {});
    setFieldErrors({});
    setPanelError(null);
    setResult(null);
    setStep('form');
  };

  const buildPayload = (): Record<string, string | number | null> => {
    const payload: Record<string, string | number | null> = {};
    if (!config) return payload;

    for (const field of config.fields) {
      const raw = (values[field.name] ?? '').trim();

      if (!raw) {
        payload[field.name] = null;
      } else if (field.value_type === 'number') {
        payload[field.name] = Number(raw);
      } else {
        payload[field.name] = raw;
      }
    }
    return payload;
  };

  const handleRunEstimate = async () => {
    if (!config || isSubmitting) return;
    if (!config.classifier_ready) {
      setPanelError(config.classifier_message);
      return;
    }

    setIsSubmitting(true);
    setPanelError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/triage`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPayload()),
      });

      const data = (await response.json().catch(() => null)) as
        | (TriageResult & { error?: string })
        | null;

      if (!response.ok) {
        setResult(null);
        setPanelError(data?.error || 'Could not complete the estimate. Please check your inputs.');
        return;
      }

      if (data) {
        setResult(data);
      }
    } catch {
      setResult(null);
      setPanelError('Unable to reach the backend service. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const formatReviewValue = (field: PublicFieldConfig): string => {
    const raw = (values[field.name] ?? '').trim();
    if (!raw) return 'Not provided';
    if (field.value_type === 'category') {
      const match = field.choices.find((c) => c.value === raw);
      return match ? match.label : raw;
    }
    return field.unit ? `${raw} ${field.unit}` : raw;
  };

  const renderField = (field: PublicFieldConfig) => {
    const val = values[field.name] ?? '';
    const error = fieldErrors[field.name];
    const isFullWidth = field.value_type === 'text' || field.name === 'arrival_type';

    return (
      <div key={field.name} className={`field ${isFullWidth ? 'field-full' : ''}`}>
        <label className="field-label" htmlFor={`field-${field.name}`}>
          {field.label}
          {field.unit ? <span className="field-unit"> ({field.unit})</span> : null}
          {field.required ? <span className="field-req"> *</span> : null}
        </label>

        {field.value_type === 'text' && (
          <textarea
            id={`field-${field.name}`}
            className={`text-input textarea-input ${error ? 'has-error' : ''}`}
            rows={3}
            value={val}
            onChange={(e) => setFieldValue(field.name, e.target.value)}
          />
        )}

        {field.value_type === 'number' && (
          <input
            id={`field-${field.name}`}
            type="text"
            inputMode="decimal"
            className={`text-input ${error ? 'has-error' : ''}`}
            value={val}
            onChange={(e) => setFieldValue(field.name, e.target.value)}
          />
        )}

        {field.value_type === 'category' && (
          <div className="option-group" role="radiogroup" aria-label={field.label}>
            {field.choices_available && field.choices.length > 0 ? (
              field.choices.map((choice) => {
                const selected = val === choice.value;
                return (
                  <button
                    key={choice.value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    className={`option-btn ${selected ? 'selected' : ''}`}
                    onClick={() => setFieldValue(field.name, choice.value)}
                  >
                    {choice.label}
                  </button>
                );
              })
            ) : (
              <p className="field-error">Answer choices couldn&apos;t load. Please try again.</p>
            )}
          </div>
        )}

        {error && <p className="field-error">{error}</p>}
      </div>
    );
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1 className="app-title">Triage Support Prototype</h1>

        <button
          type="button"
          className={`secondary-btn ${showSettings ? 'active' : ''}`}
          aria-expanded={showSettings}
          onClick={() => setShowSettings((prev) => !prev)}
        >
          {showSettings ? 'Hide hospital settings' : 'Hospital settings'}
        </button>
      </header>

      {configError && (
        <div className="banner-error">
          <span>{configError}</span>
          <button type="button" className="secondary-btn" onClick={() => void loadConfig()}>
            Try again
          </button>
        </div>
      )}

      {showSettings && config && (
        <section className="card settings-card" aria-label="Hospital settings">
          <div className="section-head">
            <h2>Hospital settings</h2>
          </div>
          <div className="field-grid">
            {fieldsBySection.hospital.map((field) => renderField(field))}
          </div>
        </section>
      )}

      <main className="main-grid">
        <section className="card intake-card">
          {!config ? (
            <p className="muted-text">Loading triage inputs...</p>
          ) : step === 'form' ? (
            <form onSubmit={handleReview} noValidate>
              {PATIENT_SECTIONS.map((section) => (
                <div key={section.key} className="form-section">
                  <div className="section-head">
                    <h2>{section.title}</h2>
                  </div>
                  <div className="field-grid">
                    {fieldsBySection[section.key].map((field) => renderField(field))}
                  </div>
                </div>
              ))}

              <div className="form-actions">
                <button type="button" className="secondary-btn" onClick={handleReset}>
                  Clear form
                </button>
                <button type="submit" className="primary-btn">
                  Review inputs
                </button>
              </div>
            </form>
          ) : (
            <div className="review-view">
              <div className="section-head">
                <h2>Review inputs</h2>
              </div>

              {PATIENT_SECTIONS.map((section) => (
                <div key={section.key} className="review-section">
                  <h3>{section.title}</h3>
                  <dl className="review-list">
                    {fieldsBySection[section.key].map((field) => (
                      <div key={field.name} className="review-row">
                        <dt>{field.label}</dt>
                        <dd>{formatReviewValue(field)}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              ))}

              <div className="review-section">
                <h3>Hospital settings</h3>
                <dl className="review-list">
                  {fieldsBySection.hospital.map((field) => (
                    <div key={field.name} className="review-row">
                      <dt>{field.label}</dt>
                      <dd>{formatReviewValue(field)}</dd>
                    </div>
                  ))}
                </dl>
              </div>

              <div className="form-actions">
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => setStep('form')}
                  disabled={isSubmitting}
                >
                  Edit inputs
                </button>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() => void handleRunEstimate()}
                  disabled={isSubmitting || !config.classifier_ready}
                >
                  {isSubmitting ? 'Running estimate...' : 'Run estimate'}
                </button>
              </div>
            </div>
          )}
        </section>

        <aside className="card results-card" aria-label="Triage results">
          <div className="section-head">
            <h2>Results</h2>
          </div>

          {config && !config.classifier_ready && (
            <div className="notice-box">
              <p>{config.classifier_message}</p>
            </div>
          )}

          {panelError && (
            <div className="notice-box error-box" role="alert">
              <p>{panelError}</p>
            </div>
          )}

          {result ? (
            <div className="result-body">
              <div className="urgency-block">
                <span className="urgency-caption">Estimated urgency</span>
                <span className="urgency-value">{result.urgency}</span>
              </div>

              <div className="result-section">
                <h3>Explanation</h3>
                <p>{result.explanation}</p>
              </div>

              {result.factors && result.factors.length > 0 && (
                <div className="result-section">
                  <h3>Key factors</h3>
                  <ul className="factor-list">
                    {result.factors.map((factor) => (
                      <li key={factor.field} className="factor-item">
                        <span className="factor-label">{factor.label}</span>
                        <span className="factor-value">{factor.value}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ) : (
            <p className="muted-text">No estimate yet.</p>
          )}
        </aside>
      </main>
    </div>
  );
}
