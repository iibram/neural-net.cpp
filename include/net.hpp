#pragma once

#include "random_device.hpp"

#include <string_view>
#include <filesystem>
#include <sstream>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <bit>



namespace fs = std::filesystem;


/**
 * @brief This class provides a neural network for training data
 */
class Net
{
public:
	static inline constexpr std::string_view VERSION = APP_NAME " v." APP_VERSION;

	Net(std::string_view filename, const uint8_t EXP, const float THRESHOLD, const float LEARN_RATE);


private:
	static inline constexpr std::string_view FMT_SUCCESS = "\nTraining SUCCESS ==> @epoch: {}, @threshold: {:.6f}, @learning rate: {:.3f}.\n";
	// static inline constexpr std::string_view FMT_EARLY_X = "\nEarly Exit! (no diff in loss) ==> @epoch: {}, @threshold: {:.6f}, @learning rate: {:.3f},\n";
	static inline constexpr std::string_view FMT_REGULAR = "\nRegular end by MAX_EPOCH ==> @epoch: {}, @threshold: {:.6f}, @learning rate: {:.3f},\n";
	static inline constexpr std::string_view FMT_TIMING	 = "Training time: {:.3f} ms ({:.2f} s).\n";
	static inline constexpr std::string_view FMT_RESTART = "Training was restarted {} time(s).\n";
	static inline constexpr std::string_view FMT_OUT	 = "out: {::.{}f}   ";
	static inline constexpr std::string_view FMT_LOSS	 = "loss: {::+.{}f}\n";
	static inline constexpr std::string_view FMT_EPOCH	 = "\nrunning epoch: {:0>8}\n=======================\n";
	static inline constexpr std::string_view FMT_INPUT	 = "smpl: {}   trgt: {}   ";
	static inline constexpr std::string_view BAR		 = "\n==============================================";

	static inline constexpr double INV_1000 = 1.0 / 1000.0;
	static inline constexpr float EPS_RATE	= 0.175f;


	static inline uint8_t EXP;					   // exponent of the maximum epoch count 2^EXP
	static inline size_t MAX_EPOCH;				   // maximum epoch count to train
	static inline float THRESHOLD;				   // threshold for each output neuron that must be fallen below
	static inline float LEARN_RATE;				   // learing rate of the net
	static inline float STAGNATION_EPS;			   // threshold for each output neuron that must be fallen below
	static inline uint8_t FMT_DECS;				   // amount of decimals to format the loss values (related to `THRESHOLD`)

	struct Sample
	{
		std::vector<float> inputs;
		std::vector<float> targets;
	};

	struct Layer
	{
		enum Activation : std::uint8_t
		{
			ReLU	= 0,
			Sigmoid = 1,
			Linear	= 2
		};

		// Layer(size_t in_size, size_t out_size, Activation act_fn, std::mt19937& rng);
		Layer(size_t in_size, size_t out_size, Activation act_fn, RandomDevice::LFSR& rnd_dvc);

		void pass_forward(const std::vector<float>& inputs);
		void back_prop(const std::vector<float>& inputs);
		void back_prop(Layer& pred);
		float back_prop(Layer& pred, const std::vector<float>& targets, std::stringstream& ss, bool write_info = false);

		float activate(float z, Activation act);
		float activate_deriv(float z, Activation act);

		std::vector<float> weights;				// weights between predecessor neurons to this layers neurons
		std::vector<float> bias;				// this layers each neurons: bias
		std::vector<float> z;					// this layers each neurons: Z-value
		std::vector<float> avg_loss;			// this layers each neurons: average loss (per weight)
		size_t in_size	= 0;					// predecessor neuron count
		size_t out_size = 0;					// this layers neuron count
		Activation act_fn;						// this layers activation function
	};

	// std::random_device rd_;							   // random device
	// std::mt19937 rng_{ rd_() };						   // mersenne twisted (random device)
	std::stringstream ss_;							   // string stream
	fs::path net_data_;								   // net_data

	std::vector<size_t> topology_;					   // the topology of this net (input, hidden_0, ..., hidden_n, output)
	std::vector<Layer> layers_;						   // layers of this net (each hidden + output)
	std::vector<Sample> samples_;					   // all possible combinations of {input & target} of this net (will be shuffled each epoch)
	std::vector<Layer::Activation> actFns_;			   // activation functions
	RandomDevice::LFSR rnd_dvc_ = {};				   // custom random device based on lfsr
	uint8_t restart_count_		= 0;				   // counter for the net restarts


	void build_net();
	void run_training();
	void store_weights();

	bool parse_file();
	std::string to_lower(std::string s);
	std::string trim(const std::string& s);

	/**
	 * @brief A very fast custom abs() for `float` values.
	 * @note Just takes all bits of the float value, but leaves the sign bit 0.
	 *
	 * @param f the `float` to apply abs() on.
	 * @return constexpr `float` /w the same value but positive.
	 */
	[[nodiscard]] static inline constexpr float fast_abs(float f) noexcept
	{
		constexpr uint32_t sign_mask = 0x7FFFFFFFu;
		const uint32_t bits			 = std::bit_cast<uint32_t>(f) & sign_mask;
		return std::bit_cast<float>(bits);
	}
};
