SELECT COUNT(*) FROM votes as v, badges as b, users as u WHERE u.Id = v.UserId AND v.UserId = b.UserId AND b.Date<='2013-02-12 11:20:47'::timestamp AND u.DownVotes>=0 AND u.DownVotes<=0;
