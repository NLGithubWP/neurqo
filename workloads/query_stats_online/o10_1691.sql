SELECT COUNT(*) FROM comments as c, votes as v, users as u WHERE u.Id = c.UserId AND u.Id = v.UserId AND c.CreationDate>='2014-05-25 00:20:59'::timestamp AND u.Reputation>=1 AND u.Reputation<=13;
