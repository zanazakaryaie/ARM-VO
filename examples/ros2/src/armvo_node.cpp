#include <memory>
#include <stdexcept>
#include <string>

#include <armvo/ARM_VO.hpp>
#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <opencv2/core/quaternion.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

using geometry_msgs::msg::PoseStamped;
using sensor_msgs::msg::Image;

class ArmVoNode : public rclcpp::Node
{
public:
    ArmVoNode() : Node("armvo_node"), config(loadConfig()), vo(config)
    {
        posePublisher = create_publisher<PoseStamped>("armvo/pose", 10);
        auto imageQos = rclcpp::SensorDataQoS();
        if (declare_parameter("reliable_images", false))
        {
            imageQos.reliable().keep_last(10);
        }
        imageSubscription = create_subscription<Image>("camera/image_raw", imageQos,
            [this](Image::ConstSharedPtr image) { track(image); });
    }

private:
    armvo::ArmVoConfig loadConfig()
    {
        const auto path = declare_parameter<std::string>("config", "");
        if (path.empty())
        {
            throw std::invalid_argument("Set the config parameter to an ARM-VO calibration file.");
        }
        return armvo::ArmVoConfig::load(path);
    }

    void track(const Image::ConstSharedPtr& image)
    {
        cv_bridge::CvImageConstPtr frame;
        try
        {
            const auto format = config.camera.pixelFormat;
            const char* encoding = format == armvo::PixelFormat::Gray ? "mono8" :
                                   format == armvo::PixelFormat::RGB ? "rgb8" : "bgr8";
            frame = cv_bridge::toCvCopy(image, encoding);
        }
        catch (const cv_bridge::Exception& error)
        {
            RCLCPP_WARN(get_logger(), "Cannot read image: %s", error.what());
            return;
        }

        armvo::Pose pose;
        const auto status = vo.isInitialized() ? vo.update(frame->image, pose) : vo.initialize(frame->image, pose);
        if (status != armvo::Status::SUCCESS && status != armvo::Status::FRAME_SKIPPED)
        {
            RCLCPP_WARN(get_logger(), "No pose for this image (ARM-VO status %d)", static_cast<int>(status));
            return;
        }

        PoseStamped message;
        message.header.stamp = image->header.stamp;
        message.header.frame_id = "initial_camera_optical_frame";
        message.pose.position.x = pose.translation(0);
        message.pose.position.y = pose.translation(1);
        message.pose.position.z = pose.translation(2);
        const auto rotation = cv::Quatf::createFromRotMat(pose.rotation).normalize();
        message.pose.orientation.x = rotation.x;
        message.pose.orientation.y = rotation.y;
        message.pose.orientation.z = rotation.z;
        message.pose.orientation.w = rotation.w;
        posePublisher->publish(message);
    }

    armvo::ArmVoConfig config;
    armvo::ArmVo vo;
    rclcpp::Publisher<PoseStamped>::SharedPtr posePublisher;
    rclcpp::Subscription<Image>::SharedPtr imageSubscription;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    try
    {
        rclcpp::spin(std::make_shared<ArmVoNode>());
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(rclcpp::get_logger("armvo_node"), "%s", error.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
}
