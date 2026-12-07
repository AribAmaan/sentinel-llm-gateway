-- Atomic worst-case budget reservation & post-call reconciliation (Section 8.3)
-- Amounts are integer micro-USD (1 USD = 1,000,000 micro-USD) to prevent float drift.
--
-- KEYS[1] = spend hash key (fields: spent_micro, reserved_micro)
-- KEYS[2] = reservation hash key (field: request_id -> reserved_micro)
-- ARGV[1] = mode ('reserve' | 'reconcile')
-- ARGV[2] = request_id
-- ARGV[3] = amount_micro (worst_case for reserve, actual_cost for reconcile)
-- ARGV[4] = cap_micro (budget cap in micro-USD)
-- ARGV[5] = ttl_seconds (window expiry)
--
-- Returns: {allowed (1|0), spent_micro, reserved_micro, remaining_micro}

local spend_key = KEYS[1]
local res_key = KEYS[2]
local mode = ARGV[1]
local req_id = ARGV[2]
local amount = tonumber(ARGV[3])
local cap = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local spent = tonumber(redis.call('HGET', spend_key, 'spent_micro') or '0')
local reserved = tonumber(redis.call('HGET', spend_key, 'reserved_micro') or '0')

if mode == 'reserve' then
  if (spent + reserved + amount) > cap then
    local rem = math.max(0, cap - spent - reserved)
    return {0, spent, reserved, rem}
  end
  reserved = reserved + amount
  redis.call('HSET', spend_key, 'spent_micro', spent, 'reserved_micro', reserved)
  redis.call('HSET', res_key, req_id, amount)
  redis.call('EXPIRE', spend_key, ttl)
  redis.call('EXPIRE', res_key, ttl)
  return {1, spent, reserved, math.max(0, cap - spent - reserved)}
end

-- reconcile (idempotent per request_id)
local prev_res = tonumber(redis.call('HGET', res_key, req_id))
if prev_res ~= nil then
  reserved = math.max(0, reserved - prev_res)
  redis.call('HDEL', res_key, req_id)
end
spent = spent + math.max(0, amount)
redis.call('HSET', spend_key, 'spent_micro', spent, 'reserved_micro', reserved)
redis.call('EXPIRE', spend_key, ttl)
return {1, spent, reserved, math.max(0, cap - spent - reserved)}
