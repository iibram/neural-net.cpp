#pragma once

#include <chrono>
#include <cstdint>
#include <random>
#include <bit>


namespace RandomDevice
{
	/**
	 * @brief A very lightweight random bit generator based on LFSR.
	 * @note Implements the `std::uniform_random_bit_generator<T>` interface. So it can be used in many <random> based functions.
	 */
	struct LFSR
	{
		using Clock		= std::chrono::steady_clock;
		using TimePoint = std::chrono::time_point<Clock, std::chrono::nanoseconds>;

		// =========================================================================
		// 		   Implementing the _UniformRandomNumberGenerator interface
		// =========================================================================
		using result_type = uint32_t;
		static constexpr result_type min() noexcept { return 1u; }
		static constexpr result_type max() noexcept { return UINT32_MAX; }
		result_type operator()() noexcept { return next_lfsr32(); }
		// =========================================================================

		LFSR() : t_init(std::chrono::time_point_cast<std::chrono::nanoseconds>(Clock::now()))
		{
			const uint32_t tmp = static_cast<std::uint32_t>((t_init.time_since_epoch().count()) >> 2);
			lfsr			   = tmp == 0 ? 0x9E3779B9u : tmp;
		}

		/**
		 * @brief Returns the difference of t_now (invocation time) to `t_init` (initialization time) in nanosenconds (shifted >> 2).
		 *
		 * @return std::uint16_t (difference of t_now - `t_init` in nanosenconds) >> 2.
		 */
		[[nodiscard]] std::uint16_t elapsed_ns() const noexcept
		{
			const auto t_now = std::chrono::time_point_cast<std::chrono::nanoseconds>(Clock::now());
			return (((t_now - t_init).count() >> 2) & 0xFFFF);
		}

		/**
		 * @brief Randomizes the current lfsr value by using the returned value of elapsed_ns (<< 16) and lfsr (>> 16).
		 */
		inline void salten_lfsr() noexcept { lfsr = (elapsed_ns() << 16u) | (lfsr >> 16u); }

		/**
		 * @brief Applies a regular LFSR step on 32 bit length.
		 *
		 * @return uint32_t random 32-bit LFSR bits for usage.
		 */
		[[nodiscard]] inline uint32_t next_lfsr32() noexcept
		{
			const uint32_t rsh1 = lfsr >> 1u;
			const uint32_t b0	= lfsr & 1u;
			const uint32_t b10	= (lfsr >> 10u) & 1u;
			const uint32_t b29	= (lfsr >> 29u) & 1u;
			const uint32_t b30	= (lfsr >> 30u) & 1u;

			const uint32_t fb = (b0 ^ b10 ^ b29 ^ b30) << 31u;
			lfsr			  = fb | rsh1;

			return lfsr;
		}

		/**
		 * @brief Applies the Galois type LFSR step on 32 bit length.
		 *
		 * @return uint32_t random 32-bit LFSR bits for usage.
		 */
		[[nodiscard]] inline uint32_t next_galois32() noexcept
		{
			constexpr uint32_t taps = (1u << 31u) | (1u << 21u) | (1u << 1u) | 1u;
			const uint32_t lsb		= lfsr & 1u;
			lfsr >>= 1u;
			if (lsb != 0u)
			{
				lfsr ^= taps;
			}

			return lfsr;
		}

		/**
		 * @brief Returns the passed random 32-bit to a float value between (-1.0, +1.0).
		 *
		 * @param rnd32 the passend random 32-bit of the LFSR.
		 * @return float the passed bits as a float value between (-1.0, 1.0).
		 */
		[[nodiscard]] static inline float to_signed_float(uint32_t rnd32) noexcept
		{
			// Sign bit + 23 mantissa bits, exponent = 127
			// -> [+1.0f, +2.0f) or (-2.0f, -1.0f]
			const uint32_t sign_bit = rnd32 & 0x80000000u;
			const uint32_t mantissa = rnd32 & 0x007FFFFFu;
			const float f			= std::bit_cast<float>(sign_bit | (127u << 23) | mantissa);

			// Branchless offset with the same sign as f:
			// +1.0f if f >= 0, -1.0f if f < 0
			const float offset = std::bit_cast<float>(sign_bit | std::bit_cast<uint32_t>(1.0f));

			// Subtracts exactly 1.0f from the value -> (-1.0f, +1.0f)
			return f - offset;
		}

	private:
		TimePoint t_init;
		uint32_t lfsr;
	};

	/**
	 * @brief Assertion for the correct implementation of a `std::std::uniform_random_bit_generator<T>`.
	 */
	static_assert(std::uniform_random_bit_generator<LFSR>);
}
