SELECT COUNT(*) FROM votes as v, badges as b, users as u WHERE u.Id = v.UserId AND v.UserId = b.UserId AND u.CreationDate>='2014-08-07 19:16:59'::timestamp AND u.DownVotes>=0 AND u.DownVotes<=0;
