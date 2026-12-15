import Text.Read (readMaybe)
import Data.Either (fromLeft, fromRight)

main :: IO ()
main = do
  print (readMaybe "3.5" :: Maybe Double, readMaybe "3" :: Maybe Double, readMaybe "x" :: Maybe Double)
  print (reads "3.5 rest" :: [(Double, String)], readMaybe "42" :: Maybe Int)
  print (fromRight 'z' (Left () :: Either () Char), fromLeft "d" (Right 3 :: Either String Int))
  print (realToFrac (3 / 4 :: Rational) :: Double, realToFrac (toRational (0.5 :: Double)) :: Double)
  print (toRational (0.75 :: Double), fromRational (3 / 4) :: Double)
