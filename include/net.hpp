#pragma once

#include "random_device.hpp"

#include <string_view>
#include <filesystem>
#include <sstream>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <vector>
#include <bit>



namespace fs = std::filesystem;


/**
 * @brief This class builds a neural network out of a passed .ini-file and trains it until it succeeds or ends regularly by hitting the passed threshold.
 * According to the file and the passed parameters intelligently selected outputs will be dumped to the console so that the user is informed in any case.
 *
 * @note This app is build in each aspect on efficiency and speed. The neural net is build layer wise on SIMD and is traversing flat 1D-vectors, just a
 * small 16 byte custom random device (based on LFSR) is used instead the heavy weight Mersenne Twister, constexpr `std::string_view` formated output
 * snippets are stored in RO, an `std::ostringstream` is collecting in safe distances and is output at the end of the training by a single sys call at
 * once, a lightning fast custom `fast_fabs()` function is performing 1 single bit transformation for the absolute calculation of floats, and many more
 * resource friendly solutions are involved for providing a leightweight neural net software for an educational purpose.
 */
class Net
{
public:
	static inline constexpr std::string_view VERSION = APP_NAME " v." APP_VERSION;

	Net(std::string_view filename, const uint8_t EXP, const float THRESHOLD, const float LEARN_RATE);


private:
	using Clock		= std::chrono::steady_clock;
	using TimePoint = Clock::time_point;

	static inline constexpr std::string_view FMT_SUCCESS  = "\nTraining SUCCESS ==> @epoch: {}, @threshold: {:.6f}, @learning rate: {:.3f}.\n";
	static inline constexpr std::string_view FMT_REGULAR  = "\nRegular end by MAX_EPOCH ==> @epoch: {}, @threshold: {:.6f}, @learning rate: {:.3f}.\n";
	static inline constexpr std::string_view FMT_TIMING	  = "Training time: {:.3f} ms ({:.2f} s)";
	static inline constexpr std::string_view FMT_SPEED	  = ", @speed: {:.0f} ns/epoch.\n";
	static inline constexpr std::string_view FMT_RESTART  = ".\nTraining was restarted {} time(s).\n";
	static inline constexpr std::string_view FMT_STAGNANT = "by stagnant plateau: {:>3}\n";
	static inline constexpr std::string_view FMT_MIN_MAX  = "by min & max delta : {:>3}\n";
	static inline constexpr std::string_view FMT_OUT	  = "out: {::.{}f}   ";
	static inline constexpr std::string_view FMT_LOSS	  = "loss: {::+.{}f}\n";
	static inline constexpr std::string_view FMT_EPOCH	  = "\nrunning epoch: {:0>8}\n=======================\n";
	static inline constexpr std::string_view FMT_INPUT	  = "smpl: {}   trgt: {}   ";
	static inline constexpr std::string_view BAR		  = "\n==============================================";

	static inline constexpr float MAX_FLOAT		 = std::numeric_limits<float>::max();			 // MAX_FLOAT value
	static inline constexpr double INV_1000		 = 1.0 / 1000.0;								 // pre divided value (1/1000)
	static inline constexpr float INV_10		 = 1.0f / 10.0f;								 // pre divided value (1/10)
	static inline constexpr float EPS_RATE		 = 0.2f;										 //
	static inline constexpr uint32_t MAX_WEIGHTS = 1 << 10;										 // max num of weights until an output is allowed


	static inline uint8_t EXP;									   // exponent of the maximum epoch count 2^EXP
	static inline size_t MAX_EPOCH;								   // maximum epoch count to train
	static inline float THRESHOLD;								   // threshold for each output neuron that must be fallen below
	static inline float LEARN_RATE;								   // learing rate of the net
	static inline float STAGNATION_EPS;							   // threshold for each output neuron that must be fallen below
	static inline uint8_t FMT_DECS;								   // amount of decimals to format the loss values (dependant on `THRESHOLD`)

	static inline constexpr uint8_t SUCCESS	 = 1u << 0;			   // training has ended successfully
	static inline constexpr uint8_t RESTART	 = 1u << 1;			   // training must be restarted
	static inline constexpr uint8_t STAGNANT = 1u << 2;			   // training has stagnated at a plateau
	static inline constexpr uint8_t LOG_OSS	 = 1u << 3;			   // LOGs are to write
	static inline constexpr uint8_t FULL_OUT = 1u << 4;			   // printing full output (when counted weights <= MAX_WEIGHTS)


	/**
	 * @brief Just a simple struct for holding input and targets of sample.
	 */
	struct Sample
	{
		std::vector<float> inputs;
		std::vector<float> targets;
	};

	/**
	 * @brief A highly optimized leightweight neural net layer which traverses 1D vectors backed by SIMD technique.
	 */
	struct Layer
	{
		static inline constexpr uint8_t CHUNKSIZE = 4;			  // IN TESTING
		static inline size_t CHUNK_N			  = 0;			  // IN TESTING

		/**
		 * @brief Enum of used activation functions
		 */
		enum Activation : std::uint8_t
		{
			ReLU	= 0,
			Sigmoid = 1,
			Linear	= 2
		};

		Layer(size_t in_size, size_t out_size, Activation act_fn, RandomDevice::LFSR& rnd_dvc);

		void pass_forward(const std::vector<float>& inputs);
		void back_prop(const std::vector<float>& inputs);
		void back_prop(Layer& pred);
		float back_prop(Layer& pred, const std::vector<float>& targets, std::ostringstream& oss, const bool write_info);

		float activate(float z, Activation act);
		float activate_deriv(float z, Activation act);
		void reset_values(RandomDevice::LFSR& rnd_dvc);

		std::vector<float> weights;				// weights between predecessor neurons to this layers neurons
		std::vector<float> bias;				// this layers each neurons: bias
		std::vector<float> z;					// this layers each neurons: Z-value
		std::vector<float> avg_loss;			// this layers each neurons: average loss (per weight)

		size_t in_size	= 0;					// predecessor neuron count
		size_t out_size = 0;					// this layers neuron count
		Activation act_fn;						// this layers activation function
	};

	std::ostringstream oss_;						   // output string stream
	fs::path net_data_;								   // net_data

	std::vector<size_t> topology_;					   // the topology of this net (input, hidden_0, ..., hidden_n, output)
	std::vector<Layer> layers_;						   // layers of this net (each hidden + output)
	std::vector<Sample> samples_;					   // all possible combinations of {input & target} of this net (will be shuffled each epoch)
	std::vector<Layer::Activation> actFns_;			   // activation functions
	RandomDevice::LFSR rnd_dvc_ = {};				   // custom random device based on LFSR
	TimePoint t_start_			= {};				   // start time of the first training loop
	uint16_t restart_count_		= 0;				   // counter for the net restarts
	uint16_t stagnant_plat_		= 0;				   // counter for the net restarts by a stagnant plateau
	uint16_t max_min_delta_		= 0;				   // counter for the net restarts by max min loss delta
	uint8_t state_				= 0;				   // state/mode flags for the training (bit based)


	void control_net();
	void run_training();
	void print_output();

	bool parse_file();
	std::string to_lower(std::string s);
	std::string trim(const std::string& s);

	/**
	 * @brief A very fast custom fabs() for `float` values.
	 * @note Just takes all bits of the float value, but leaves the sign bit 0.
	 *
	 * @param f the `float` to apply fabs() on.
	 * @return constexpr `float` /w the same value but positive.
	 */
	[[nodiscard]] static inline constexpr float fast_fabs(float f) noexcept
	{
		constexpr uint32_t sign_mask = 0x7FFFFFFFu;
		const uint32_t bits			 = std::bit_cast<uint32_t>(f) & sign_mask;
		return std::bit_cast<float>(bits);
	}
};
