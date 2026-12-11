import Control.Monad

main :: IO ()
main = do
  print (join [[1], [2, 3 :: Int]])
  print (join (Just (Just 'x')))
  print (join (Just (Nothing :: Maybe Int)))
  print (join (Right (Left "e") :: Either String (Either String Int)))
  r <- join (return (return (7 :: Int)))
  print r
  join (return (putStrLn "io"))
