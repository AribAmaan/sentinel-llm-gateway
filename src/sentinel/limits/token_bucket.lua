-- Atomic dual token bucket (RPM + TPM) for Redis (Section 8.2)
-- Supports mode = 'consume' (upfront request + estimated tokens) and 'reconcile' (post-call delta).
--
-- KEYS[1] = rpm bucket key (hash: tokens, ts)
-- KEYS[2] = tpm bucket key (hash: tokens, ts)
-- ARGV[1] = now_ms (epoch float milliseconds)
-- ARGV[2] = rpm_capacity (requests per minute)
-- ARGV[3] = tpm_capacity (tokens per minute)
-- ARGV[4] = req_cost (usually 1 for consume, 0 for reconcile)
-- ARGV[5] = token_delta (positive to consume, negative to refund on reconcile)
-- ARGV[6] = mode ('consume' or 'reconcile')
--
-- Returns: {allowed (1|0), rpm_remaining, tpm_remaining, retry_after_ms}

local rpm_key = KEYS[1]
local tpm_key = KEYS[2]
local now_ms = tonumber(ARGV[1])
local rpm_cap = tonumber(ARGV[2])
local tpm_cap = tonumber(ARGV[3])
local req_cost = tonumber(ARGV[4])
local tok_delta = tonumber(ARGV[5])
local mode = ARGV[6]

local rpm_rate = rpm_cap / 60000.0
local tpm_rate = tpm_cap / 60000.0

local function refill(key, cap, rate)
  local vals = redis.call('HMGET', key, 'tokens', 'ts')
  local tokens = tonumber(vals[1])
  local last_ts = tonumber(vals[2])
  if tokens == nil or last_ts == nil then
    return cap
  end
  local elapsed = math.max(0, now_ms - last_ts)
  return math.min(cap, tokens + elapsed * rate)
end

local rpm_tokens = refill(rpm_key, rpm_cap, rpm_rate)
local tpm_tokens = refill(tpm_key, tpm_cap, tpm_rate)

if mode == 'reconcile' then
  -- Refund or deduct actual-vs-estimated tokens without failing the completed call
  tpm_tokens = math.min(tpm_cap, math.max(0, tpm_tokens - tok_delta))
  redis.call('HMSET', tpm_key, 'tokens', tpm_tokens, 'ts', now_ms)
  redis.call('PEXPIRE', tpm_key, 120000)
  return {1, math.floor(rpm_tokens), math.floor(tpm_tokens), 0}
end

if rpm_tokens >= req_cost and tpm_tokens >= tok_delta then
  rpm_tokens = rpm_tokens - req_cost
  tpm_tokens = tpm_tokens - tok_delta
  redis.call('HMSET', rpm_key, 'tokens', rpm_tokens, 'ts', now_ms)
  redis.call('PEXPIRE', rpm_key, 120000)
  redis.call('HMSET', tpm_key, 'tokens', tpm_tokens, 'ts', now_ms)
  redis.call('PEXPIRE', tpm_key, 120000)
  return {1, math.floor(rpm_tokens), math.floor(tpm_tokens), 0}
end

local wait_rpm = 0
if rpm_tokens < req_cost and rpm_rate > 0 then
  wait_rpm = (req_cost - rpm_tokens) / rpm_rate
end
local wait_tpm = 0
if tpm_tokens < tok_delta and tpm_rate > 0 then
  wait_tpm = (tok_delta - tpm_tokens) / tpm_rate
end
local retry_ms = math.ceil(math.max(wait_rpm, wait_tpm, 100))

return {0, math.floor(math.max(0, rpm_tokens)), math.floor(math.max(0, tpm_tokens)), retry_ms}
