import Control.Monad
safeDiv :: Int -> Int -> Either String Int
safeDiv _ 0 = Left "div0"
safeDiv a b = Right (a `div` b)
loopM :: Maybe Int
loopM = forever Nothing
main :: IO ()
main = do
  print (forever Nothing :: Maybe ())
  print (forever (Left "stop") :: Either String ())
  print (forever [] :: [Int])
  print loopM
  print (forever (safeDiv 1 0) :: Either String ())
  print (void (forever (Nothing :: Maybe Int)) :: Maybe ())
